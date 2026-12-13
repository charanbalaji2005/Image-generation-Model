"""ACIGE orchestrator: routing -> generation -> evaluation -> correction -> refinement.

The ``Engine`` owns every long-lived object (model store, memory manager, the
four model adapters, router, image store, adapter registry). All dependencies
are created in ``Engine.create`` and can be replaced in tests.
"""

from __future__ import annotations

import logging
import secrets
import time
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..correction import masks as M
from ..correction.engine import CorrectionEngine
from ..correction.masked_denoising import regional_regenerate
from ..correction.refinement import upscale_and_refine
from ..evaluation.candidate_ranker import Candidate, Evaluator
from ..evaluation.quality_metrics import measure, region_preservation
from ..generation.adjust import apply_adjustments
from ..generation.instructions import EditPlan, parse_instruction
from ..models.base import AdapterRef, GenerateParams, ImageModel, ModelOutput, ProgressSink
from ..models.pixart import PixArtAlpha
from ..models.sana import Sana
from ..models.stable_diffusion import StableDiffusion15
from ..models.wurstchen import Wurstchen
from .adapters import AdapterRegistry
from .configuration import MODE_POLICIES, EngineSettings, GenerationMode, ModePolicy
from .exceptions import (
    AdapterIncompatibleError,
    InsufficientResourcesError,
    InvalidRequestError,
    ModelNotInstalledError,
    UnsupportedOperationError,
)
from .image_store import ImageStore
from .memory_manager import MemoryManager, free_memory
from .model_registry import MODEL_KEYS, MODEL_SPECS, ModelStore
from .model_router import ModelRouter, RouterStats
from .schemas import DEFAULT_NEGATIVE, CorrectRequest, EditRequest, GenerationRequest

log = logging.getLogger(__name__)


def allocate(pool: int, k: int) -> list[int]:
    k = max(1, min(k, pool))
    alloc = [1] * k
    alloc[0] += pool - k
    return alloc


class Engine:
    def __init__(
        self,
        settings: EngineSettings,
        store: ModelStore,
        memory: MemoryManager,
        models: dict[str, ImageModel],
        router: ModelRouter,
        images: ImageStore,
        adapters: AdapterRegistry,
    ) -> None:
        self.settings = settings
        self.store = store
        self.memory = memory
        self.models = models
        self.router = router
        self.images = images
        self.adapters = adapters
        self.evaluator = Evaluator(probe=self._probe)

    @classmethod
    def create(cls, settings: EngineSettings | None = None, hf_token: str | None = None) -> Engine:
        settings = settings or EngineSettings()
        settings.ensure_dirs()
        store = ModelStore(settings.models_dir, settings.state_dir, token=hf_token)
        models: dict[str, ImageModel] = {
            "sd15": StableDiffusion15(store),
            "sana": Sana(store),
            "pixart": PixArtAlpha(store),
            "wurstchen": Wurstchen(store),
        }
        return cls(
            settings=settings,
            store=store,
            memory=MemoryManager(settings),
            models=models,
            router=ModelRouter(RouterStats(settings.state_dir / "router_stats.json")),
            images=ImageStore(settings.outputs_dir),
            adapters=AdapterRegistry(settings.adapters_dir),
        )

    # ------------------------------------------------------------------ helpers
    def installed(self) -> set[str]:
        return {k for k in MODEL_KEYS if self.store.is_installed(k)}

    def activate(self, key: str, progress: ProgressSink | None = None) -> ImageModel:
        if key not in self.installed():
            raise ModelNotInstalledError(f"{MODEL_SPECS[key].display_name} is not installed")  # type: ignore[index]
        model = self.models[key]
        if not model.is_loaded and progress is not None:
            progress.stage("loading_model", f"Loading {model.spec.display_name}", model=key)
        self.memory.activate(model)
        return model

    def _sd(self, progress: ProgressSink | None = None) -> StableDiffusion15:
        m = self.activate("sd15", progress)
        assert isinstance(m, StableDiffusion15)
        return m

    def _probe(self, image: Image.Image, prompt: str) -> Any:
        if "sd15" not in self.installed():
            return None
        return self._sd().probe(image, prompt)

    def _adapter_refs(self, selections: list[Any], model_key: str, notes: list[str]) -> list[AdapterRef]:
        refs = []
        for s in selections:
            info, path = self.adapters.get(s.name)
            if info.architecture != model_key:
                notes.append(f"adapter '{s.name}' ({info.architecture}) skipped for {model_key}")
                continue
            refs.append(AdapterRef(name=info.name, path=path, weight=s.weight))
        return refs

    def _size_for(self, model: ImageModel, req: GenerationRequest) -> tuple[int, int]:
        if req.width and req.height:
            w, h = model.snap_size(req.width, req.height)
        else:
            w, h = model.native_size_for(req.aspect())
        if req.output_long_side and req.output_long_side < max(w, h):
            s = req.output_long_side / max(w, h)
            w, h = model.snap_size(int(w * s), int(h * s))
        return w, h

    def _params_for(
        self,
        model: ImageModel,
        req: GenerationRequest,
        seed: int,
        n: int,
        policy: ModePolicy,
        notes: list[str],
        capture: bool,
    ) -> GenerateParams:
        spec = model.spec
        w, h = self._size_for(model, req)
        steps = req.steps or max(4, round(spec.default_steps * policy.step_scale))
        neg = req.negative_prompt
        if model.key == "sd15" and req.use_default_negative and not neg:
            neg = DEFAULT_NEGATIVE
        sched = req.scheduler if req.scheduler in spec.schedulers else "default"
        if req.scheduler not in ("default", sched):
            notes.append(f"scheduler '{req.scheduler}' not compatible with {model.key}; native scheduler used")
        return GenerateParams(
            prompt=req.prompt,
            negative_prompt=neg,
            width=w,
            height=h,
            steps=steps,
            guidance=req.guidance if req.guidance is not None else spec.default_guidance,
            seed=seed,
            num_images=n,
            scheduler=sched,
            guidance_schedule=req.guidance_schedule if model.key == "sd15" else "constant",
            adapters=self._adapter_refs(req.adapters, model.key, notes),
            capture_attention=capture,
        )

    def _oom_retry(self, fn: Any, params: GenerateParams, progress: ProgressSink) -> tuple[ModelOutput, GenerateParams]:
        try:
            return fn(params), params
        except torch.OutOfMemoryError:
            free_memory()
            smaller = replace(
                params, num_images=1, width=int(params.width * 0.75) // 8 * 8, height=int(params.height * 0.75) // 8 * 8
            )
            progress.stage("recovering", f"Out of GPU memory - retrying at {smaller.width}x{smaller.height}")
            try:
                return fn(smaller), smaller
            except torch.OutOfMemoryError as exc:
                free_memory()
                raise InsufficientResourcesError("Out of GPU memory even after reducing resolution") from exc

    def _correction_engine(self, keep_intermediates: bool, parent: dict[str, Any]) -> CorrectionEngine:
        def save(img: Image.Image, meta: dict[str, Any]) -> str:
            iid = self.images.save(img, {**parent, **meta, "intermediate": True})
            return iid

        return CorrectionEngine(
            activate=lambda k: self.activate(k),
            installed=self.installed,
            evaluator=self.evaluator,
            target=self.settings.quality_target,
            min_improvement=self.settings.min_improvement,
            time_budget_s=self.settings.correction_time_budget_s,
            save_intermediate=save if keep_intermediates else None,
        )

    def _sd_params(
        self,
        prompt: str,
        negative: str,
        seed: int,
        adapters: list[Any],
        notes: list[str],
        steps: int | None = None,
        guidance: float | None = None,
        scheduler: str = "default",
    ) -> GenerateParams:
        spec = MODEL_SPECS["sd15"]
        return GenerateParams(
            prompt=prompt,
            negative_prompt=negative or DEFAULT_NEGATIVE,
            steps=steps or 30,
            guidance=guidance if guidance is not None else spec.default_guidance,
            seed=seed,
            scheduler=scheduler if scheduler in spec.schedulers else "default",
            adapters=self._adapter_refs(adapters, "sd15", notes) if "sd15" in self.installed() else [],
        )

    # ---------------------------------------------------------------- generate
    def generate(self, req: GenerationRequest, progress: ProgressSink) -> dict[str, Any]:
        installed = self.installed()
        if not installed:
            raise ModelNotInstalledError("No models are installed. Run: python -m image_engine models download sd15")
        policy = MODE_POLICIES[req.mode]
        seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
        notes: list[str] = []
        forced = None if req.model == "auto" else req.model
        if req.reference_image_id:
            if forced not in (None, "sd15"):
                raise UnsupportedOperationError("Reference-guided generation uses SD 1.5 image-to-image only")
            forced = "sd15"
            notes.append("reference image: SD 1.5 image-to-image (the other three have no img2img pipeline)")
        info = self.memory.refresh()
        target_long = req.output_long_side or 0
        t_start = time.perf_counter()
        with self.memory.track() as res:
            decision = self.router.route(
                req.prompt,
                installed=installed,
                target_long_side=target_long or 512,
                mode=req.mode.value,
                device=info.device,
                free_ram_gb=info.ram_available_gb,
                forced=forced,
            )
            if not decision.ranked:
                raise ModelNotInstalledError(f"No usable model: {decision.excluded}")
            progress.stage("routing", f"Selected {decision.ranked[0].model}", routing=decision.as_dict())
            n_out = req.num_images
            pool = max(n_out, policy.candidates)
            model_keys = [c.model for c in decision.ranked][: (1 if forced else policy.max_models)]
            alloc = allocate(pool, len(model_keys))
            use_attn = (
                req.mode in (GenerationMode.QUALITY, GenerationMode.ULTRA, GenerationMode.RESEARCH)
                and "sd15" in installed
            )
            candidates: list[Candidate] = []
            next_seed = seed
            for key, count in zip(model_keys, alloc, strict=False):
                model = self.activate(key, progress)
                capture = key == "sd15" and req.mode == GenerationMode.RESEARCH
                params = self._params_for(model, req, next_seed, count, policy, notes, capture)
                next_seed += count
                ref: Image.Image | None = None
                strength = 1.0
                if req.reference_image_id:
                    ref = self.images.load(req.reference_image_id).resize(
                        (params.width, params.height), Image.Resampling.LANCZOS
                    )
                    strength = round(1.0 - 0.8 * req.reference_strength, 3)

                def run(
                    p: GenerateParams, _ref: Image.Image | None = ref, _s: float = strength, _m: ImageModel = model
                ) -> ModelOutput:
                    if _ref is not None:
                        return _m.img2img(_ref, p, _s, progress)
                    return _m.txt2img(p, progress)

                per_call = count if key == "sd15" else 1
                for start in range(0, count, per_call):
                    p = replace(params, seed=params.seed + start, num_images=min(per_call, count - start))
                    t0 = time.perf_counter()
                    out, used = self._oom_retry(run, p, progress)
                    dt = (time.perf_counter() - t0) / max(1, len(out.images))
                    for j, im in enumerate(out.images):
                        att = out.attention[j] if isinstance(out.attention, list) else None
                        candidates.append(Candidate(im, key, used.seed + j, used, out.nsfw[j], dt, att))
            progress.stage("evaluating", f"Scoring {len(candidates)} candidate(s)")
            self.evaluator.evaluate(candidates, req.prompt, use_attn, progress)
            for c in candidates:
                self.router.stats.record(c.model, decision.analysis.category, c.score, c.seconds)
            ranked = Evaluator.rank(candidates)
            outputs = ranked[:n_out]
            for i, c in enumerate(ranked):
                progress.stage(
                    "candidate",
                    f"Candidate {i + 1}: {c.model} score {c.score:.3f}",
                    rank=i + 1,
                    model=c.model,
                    score=c.score,
                )

            parent = {"prompt": req.prompt, "mode": req.mode.value}
            corr_summary = None
            iters = req.correction_iterations if req.correction_iterations is not None else policy.correction_iterations
            iters = min(iters, self.settings.max_correction_iterations if req.correction_iterations is None else 10)
            best = outputs[0]
            if iters > 0 and not best.nsfw and best.report is not None:
                corr = self._correction_engine(policy.keep_intermediates, parent)
                base = self._sd_params(
                    req.prompt, req.negative_prompt, best.seed, req.adapters, notes, scheduler=req.scheduler
                )
                fallback = [c.model for c in decision.ranked if c.model != best.model]
                cres = corr.run(
                    best.image,
                    best.report,
                    base,
                    best.model,
                    progress,
                    max_iterations=iters,
                    fallback_models=fallback,
                    use_attention=use_attn,
                )
                best.image, best.report = cres.image, cres.report
                if cres.model != best.model:
                    best.meta["corrected_by"] = cres.model
                corr_summary = cres.summary()

            hires: list[dict[str, Any]] = []
            for o in outputs:
                need = target_long and target_long > max(o.image.size)
                if need or policy.hires_refine:
                    goal = target_long if need else max(o.image.size)
                    sd = self._sd(progress) if (policy.hires_refine and "sd15" in installed) else None
                    p = self._sd_params(req.prompt, req.negative_prompt, o.seed, req.adapters, notes)
                    if goal > max(o.image.size):
                        o.image, meta = upscale_and_refine(sd, o.image, goal, p, progress)
                    else:
                        meta = {"native_size": list(o.image.size), "resized": False, "refined": False}
                    hires.append(meta)
                else:
                    hires.append({"native_size": list(o.image.size), "resized": False, "refined": False})

            progress.stage("saving", "Saving output")
            results = []
            for i, o in enumerate(outputs):
                assert o.report is not None
                meta = {
                    "kind": "generation",
                    "rank": i + 1,
                    "prompt": req.prompt,
                    "negative_prompt": o.params.negative_prompt,
                    "model": o.model,
                    "seed": o.seed,
                    "steps": o.params.steps,
                    "guidance": o.params.guidance,
                    "scheduler": o.params.scheduler,
                    "native_width": o.params.width,
                    "native_height": o.params.height,
                    "adapters": [{"name": a.name, "weight": a.weight} for a in o.params.adapters],
                    "mode": req.mode.value,
                    "quality": o.report.as_dict(),
                    "resolution": hires[i],
                    "nsfw_filtered": o.nsfw,
                    "generation_seconds": round(o.seconds, 2),
                    **o.meta,
                }
                if i == 0 and corr_summary:
                    meta["correction"] = corr_summary
                meta["id"] = self.images.save(o.image, meta)
                results.append(meta)
            intermediates = []
            if policy.keep_intermediates:
                for c in ranked[n_out:]:
                    assert c.report is not None
                    intermediates.append(
                        self.images.save(
                            c.image,
                            {
                                **parent,
                                "kind": "candidate",
                                "model": c.model,
                                "seed": c.seed,
                                "quality": c.report.as_dict(),
                                "intermediate": True,
                            },
                        )
                    )
        return {
            "images": results,
            "routing": decision.as_dict(),
            "correction": corr_summary,
            "intermediates": intermediates,
            "notes": notes,
            "seed": seed,
            "mode": req.mode.value,
            "resources": res.as_dict() | {"device": info.device, "gpu": info.gpu_name},
            "total_seconds": round(time.perf_counter() - t_start, 2),
        }

    # -------------------------------------------------------------------- edit
    def _mask_for(self, plan: EditPlan, image: Image.Image, user_mask: np.ndarray | None) -> np.ndarray | None:
        if plan.mask_source == "user":
            return user_mask
        if plan.mask_source == "background":
            m = M.background_mask(image)
            return m if user_mask is None else np.maximum(m, user_mask)
        if plan.mask_source == "attention":
            maps = self._sd().probe(image, plan.target)
            heat = maps.word_map(plan.target, image.size) if maps is not None else None
            if heat is None:
                raise InvalidRequestError(
                    f"Couldn't locate '{plan.target}' automatically - brush over it and try again"
                )
            return M.mask_from_heatmap(heat)
        return None

    def edit(self, req: EditRequest, user_mask_img: Image.Image | None, progress: ProgressSink) -> dict[str, Any]:
        image = self.images.load(req.image_id)
        src_meta = self.images.meta(req.image_id)
        user_mask = M.to_mask_array(user_mask_img, image.size) if user_mask_img is not None else None
        if user_mask is not None and user_mask.max() == 0:
            user_mask = None
        context = req.context_prompt or src_meta.get("prompt", "")
        if req.region_prompt:
            if user_mask is None:
                raise InvalidRequestError("Regional regeneration needs a brushed selection")
            plan = EditPlan(
                op="replace",
                prompt=", ".join(x for x in (req.region_prompt, context) if x),
                strength=req.strength or 0.75,
                mask_source="user",
                target="selection",
            )
        else:
            if not req.instruction.strip():
                raise InvalidRequestError("Provide an instruction or a region prompt")
            plan = parse_instruction(req.instruction, has_mask=user_mask is not None, context_prompt=context)
            if not plan.supported:
                raise UnsupportedOperationError(plan.message)
            if plan.needs_mask:
                raise InvalidRequestError(plan.message or "Brush over the region to edit, then apply again")
            if req.strength is not None:
                plan.strength = req.strength
        seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
        notes: list[str] = []
        progress.stage("planning", plan.message or f"Operation: {plan.op}", plan=plan.as_dict())
        before = measure(image)
        mask: np.ndarray | None = None
        extra: dict[str, Any] = {}
        t0 = time.perf_counter()
        with self.memory.track() as res:
            if plan.op == "adjust":
                out = apply_adjustments(image, plan.adjust)
            elif plan.op == "cutout":
                bg = self._mask_for(plan, image, user_mask)
                assert bg is not None
                mask = bg
                alpha = (255 - (M.feather(bg, 2) * 255)).clip(0, 255).astype(np.uint8)
                out = image.convert("RGBA")
                out.putalpha(Image.fromarray(alpha))
            elif plan.op == "auto_correct":
                corr = self._correction_engine(False, {"prompt": context})
                base = self._sd_params(context or req.instruction, req.negative_prompt, seed, req.adapters, notes)
                cres = corr.run(
                    image,
                    before,
                    base,
                    src_meta.get("model", "upload"),
                    progress,
                    max_iterations=3,
                    fallback_models=[],
                    use_attention=False,
                )
                out = cres.image
                extra["correction"] = cres.summary()
            else:
                params = self._sd_params(
                    plan.prompt or context,
                    req.negative_prompt,
                    seed,
                    req.adapters,
                    notes,
                    req.steps,
                    req.guidance,
                    req.scheduler,
                )
                if plan.op == "upscale":
                    sd = self._sd(progress) if "sd15" in self.installed() else None
                    out, extra["resolution"] = upscale_and_refine(
                        sd, image, int(max(image.size) * plan.upscale), params, progress, plan.strength
                    )
                else:
                    sd = self._sd(progress)
                    if plan.op == "outpaint":
                        px = {
                            k: int(v * (image.width if k in ("left", "right") else image.height)) // 8 * 8
                            for k, v in plan.outpaint.items()
                        }
                        canvas, mask = M.outpaint_canvas(
                            image, px.get("left", 0), px.get("right", 0), px.get("top", 0), px.get("bottom", 0)
                        )
                        out = regional_regenerate(
                            sd,
                            canvas,
                            mask,
                            params,
                            1.0,
                            progress,
                            feather_px=24,
                            grow_px=8,
                            crop_threshold=0.0,
                            work_long_side=min(1024, max(canvas.size)),
                        )
                    else:
                        mask = self._mask_for(plan, image, user_mask)
                        if mask is None:
                            work = image
                            if max(image.size) > 768:
                                s = 768 / max(image.size)
                                work = image.resize(
                                    (int(image.width * s), int(image.height * s)), Image.Resampling.LANCZOS
                                )
                                notes.append("global edit ran at 768px and was resized back (Lanczos)")
                            out = (
                                sd.img2img(work, params, plan.strength, progress)
                                .images[0]
                                .resize(image.size, Image.Resampling.LANCZOS)
                            )
                        else:
                            if mask.max() == 0:
                                raise InvalidRequestError("The selection is empty")
                            init = M.opencv_fill(image, M.dilate(mask, 8)) if plan.op == "remove" else None
                            out = regional_regenerate(sd, image, mask, params, plan.strength, progress, init=init)
        after = measure(out)
        preserved = None
        if mask is not None and out.size == image.size and plan.op != "cutout":
            preserved = region_preservation(image, out, M.dilate(mask, 40))
        progress.stage("saving", "Saving edited image")
        meta = {
            "kind": "edit",
            "source_image": req.image_id,
            "instruction": req.instruction,
            "region_prompt": req.region_prompt,
            "prompt": plan.prompt or context,
            "plan": plan.as_dict(),
            "model": "opencv" if plan.op in ("adjust", "cutout") else "sd15",
            "seed": seed,
            "notes": notes,
            "quality_before": before.as_dict(),
            "quality": after.as_dict(),
            "protected_region_ssim": preserved,
            **extra,
        }
        meta["id"] = self.images.save(out, meta)
        if mask is not None:
            meta["mask_id"] = self.images.save(Image.fromarray(mask), {"kind": "mask", "intermediate": True})
        return {
            "images": [meta],
            "plan": plan.as_dict(),
            "notes": notes,
            "resources": res.as_dict(),
            "total_seconds": round(time.perf_counter() - t0, 2),
        }

    # ------------------------------------------------------------------ correct
    def correct(self, req: CorrectRequest, user_mask_img: Image.Image | None, progress: ProgressSink) -> dict[str, Any]:
        image = self.images.load(req.image_id)
        src_meta = self.images.meta(req.image_id)
        prompt = req.prompt or src_meta.get("prompt", "")
        user_mask = M.to_mask_array(user_mask_img, image.size) if user_mask_img is not None else None
        if user_mask is not None and user_mask.max() == 0:
            user_mask = None
        if "sd15" not in self.installed():
            raise ModelNotInstalledError("Correction requires Stable Diffusion 1.5")
        seed = req.seed if req.seed is not None else secrets.randbelow(2**31)
        notes: list[str] = []
        t0 = time.perf_counter()
        with self.memory.track() as res:
            before = measure(image)
            base = self._sd_params(prompt, req.negative_prompt, seed, [], notes)
            corr = self._correction_engine(False, {"prompt": prompt})
            cres = corr.run(
                image,
                before,
                base,
                src_meta.get("model", "upload"),
                progress,
                max_iterations=req.iterations,
                fallback_models=[],
                user_mask=user_mask,
            )
        progress.stage("saving", "Saving corrected image")
        meta = {
            "kind": "correction",
            "source_image": req.image_id,
            "prompt": prompt,
            "model": cres.model,
            "seed": seed,
            "quality_before": before.as_dict(),
            "quality": cres.report.as_dict(),
            "correction": cres.summary(),
        }
        meta["id"] = self.images.save(cres.image, meta)
        return {
            "images": [meta],
            "correction": cres.summary(),
            "resources": res.as_dict(),
            "total_seconds": round(time.perf_counter() - t0, 2),
        }

    # ----------------------------------------------------------------- reports
    def model_report(self) -> list[dict[str, Any]]:
        out = []
        for key in MODEL_KEYS:
            spec = MODEL_SPECS[key]
            lock = self.store.read_lock(key)
            prog = self.store.progress(key)
            model = self.models[key]
            out.append(
                {
                    "key": key,
                    "spec": spec.model_dump(),
                    "installed": self.store.is_installed(key),
                    "loaded": model.is_loaded,
                    "installed_bytes": self.store.installed_bytes(key),
                    "download_bytes": sum(r.get("total_bytes", 0) for r in lock["repos"]) if lock else None,
                    "revisions": [
                        {
                            "repo": r["repo_id"],
                            "commit": r["commit"],
                            "variant": r.get("use_variant"),
                            "license": r.get("license"),
                        }
                        for r in lock["repos"]
                    ]
                    if lock
                    else [],
                    "capabilities": sorted(c.value for c in model.capabilities()),
                    "progress": prog.model_dump(),
                    "stats": {cat: v for cat, v in self.router.stats.data.get(key, {}).items()},
                }
            )
        return out

    def validate_adapter_for(self, name: str, model_key: str) -> None:
        info, _ = self.adapters.get(name)
        if info.architecture != model_key:
            raise AdapterIncompatibleError(f"adapter '{name}' targets {info.architecture}, not {model_key}")

    def system_report(self) -> dict[str, Any]:
        info = self.memory.refresh()
        return asdict(info) | {
            "resident_model": self.memory.resident,
            "low_vram_mode": self.memory.ctx.low_vram,
            "text_encoder_device": self.memory.ctx.text_encoder_device,
        }
