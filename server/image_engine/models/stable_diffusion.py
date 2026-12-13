"""Stable Diffusion 1.5: text-to-image, image-to-image, masked denoising and LoRA.

Masked regeneration uses the *standard* 4-channel SD 1.5 UNet through
``StableDiffusionInpaintPipeline.from_pipe``. With a 4-channel UNet Diffusers
runs latent-blend masked denoising: at every step the unmasked area is reset to
the (noised) original latents, so no separate inpainting checkpoint is needed.
"""

from __future__ import annotations

import contextlib
import logging
import re
from typing import Any

import torch
from PIL import Image

from ..core.exceptions import UnsupportedOperationError
from ..core.memory_manager import RuntimeContext, free_memory
from ..generation.attention import AttentionMaps, capture, probe_attention
from ..generation.schedulers import make_scheduler
from .base import (
    AdapterRef,
    Capability,
    GenerateParams,
    ImageModel,
    ModelOutput,
    ProgressSink,
    seeded_generators,
    step_callback,
)

log = logging.getLogger(__name__)

# Linear approximation of the SD 1.x VAE decoder, used only for cheap live previews.
_SD_LATENT_RGB = torch.tensor(
    [[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350], [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]]
)


def sd_latent_preview(latents: torch.Tensor) -> Image.Image:
    lat = latents[0].detach().float().cpu()
    rgb = torch.einsum("chw,cr->rhw", lat, _SD_LATENT_RGB)
    arr = ((rgb + 1) / 2).clamp(0, 1).mul(255).byte().permute(1, 2, 0).numpy()
    img = Image.fromarray(arr)
    return img.resize((img.width * 2, img.height * 2), Image.Resampling.BILINEAR)


def _adapter_id(name: str) -> str:
    return re.sub(r"\W", "_", name)[:64] or "adapter"


class StableDiffusion15(ImageModel):
    key = "sd15"

    def __init__(self, store: Any) -> None:
        super().__init__(store)
        self.pipe: Any = None
        self._img2img: Any = None
        self._inpaint: Any = None
        self._sched_config: Any = None
        self._loaded_adapters: dict[str, str] = {}
        self._offload = False

    @property
    def is_loaded(self) -> bool:
        return self.pipe is not None

    def load(self, ctx: RuntimeContext) -> None:
        if self.pipe is not None:
            return
        from diffusers import (
            StableDiffusionImg2ImgPipeline,
            StableDiffusionInpaintPipeline,
            StableDiffusionPipeline,
        )

        self.store.require(self.key)
        path = self.store.repo_dir(self.key, "main")
        kwargs: dict[str, Any] = {"dtype": ctx.dtype, "use_safetensors": True, "local_files_only": True}
        variant = self.store.variant_for(self.key, "main")
        if variant:
            kwargs["variant"] = variant
        if not ctx.settings.sd15_safety_checker or not (path / "safety_checker").exists():
            kwargs.update(safety_checker=None, requires_safety_checker=False)
        pipe = StableDiffusionPipeline.from_pretrained(str(path), **kwargs)
        pipe.set_progress_bar_config(disable=True)
        self._sched_config = pipe.scheduler.config
        # Derived pipelines share every component with the base pipeline (no extra memory).
        self._img2img = StableDiffusionImg2ImgPipeline.from_pipe(pipe, dtype=ctx.dtype)
        self._inpaint = StableDiffusionInpaintPipeline.from_pipe(pipe, dtype=ctx.dtype)
        for p in (self._img2img, self._inpaint):
            p.set_progress_bar_config(disable=True)
        # SD 1.5 in fp16 needs about 2.5-3 GB including the safety checker: keep it resident
        # unless the GPU is very small.
        self._offload = ctx.is_cuda and ctx.total_vram_gb < 4.5
        if not self._offload:
            pipe.to(ctx.device)
        pipe.vae.enable_slicing()
        self.pipe = pipe
        self.ctx = ctx
        log.info("SD 1.5 loaded on %s (offload=%s)", ctx.device, self._offload)

    def unload(self) -> None:
        for name in ("_img2img", "_inpaint", "pipe"):
            p = getattr(self, name)
            if p is not None and hasattr(p, "maybe_free_model_hooks"):
                with contextlib.suppress(Exception):
                    p.maybe_free_model_hooks()
            setattr(self, name, None)
        self._loaded_adapters.clear()
        free_memory()

    def capabilities(self) -> set[Capability]:
        return {Capability.TXT2IMG, Capability.IMG2IMG, Capability.MASKED, Capability.LORA, Capability.ATTENTION}

    # helpers -----------------------------------------------------------------
    def _prepare(self, pipe: Any, params: GenerateParams, width: int, height: int) -> None:
        sched = make_scheduler("sd15", params.scheduler, self._sched_config)
        if sched is not None:
            pipe.scheduler = sched
        self._apply_adapters(params.adapters)
        if self._offload:
            pipe.enable_model_cpu_offload()
        if width * height > 1024 * 1024:
            pipe.vae.enable_tiling()
        else:
            pipe.vae.disable_tiling()

    def _apply_adapters(self, adapters: list[AdapterRef]) -> None:
        pipe = self.pipe
        if not adapters:
            if self._loaded_adapters:
                pipe.disable_lora()
            return
        names, weights = [], []
        for a in adapters:
            aid = _adapter_id(a.name)
            if aid not in self._loaded_adapters:
                pipe.load_lora_weights(str(a.path), adapter_name=aid)
                self._loaded_adapters[aid] = str(a.path)
            names.append(aid)
            weights.append(float(a.weight))
        pipe.enable_lora()
        pipe.set_adapters(names, adapter_weights=weights)

    @staticmethod
    def _guidance_hook(params: GenerateParams) -> Any:
        if params.guidance_schedule != "linear_decay" or params.guidance <= 1.5:
            return None
        g0 = params.guidance
        g1 = max(1.5, 0.5 * g0)
        total = max(1, params.steps)

        def hook(pipe: Any, step: int, _kw: dict[str, Any]) -> None:
            # Stays above 1.0 so the classifier-free-guidance batch layout never changes mid-run.
            frac = min(1.0, (step + 1) / total)
            pipe._guidance_scale = g1 + (g0 - g1) * (1.0 - frac)

        return hook

    @staticmethod
    def _nsfw(out: Any, n: int) -> list[bool]:
        flags = getattr(out, "nsfw_content_detected", None)
        return [bool(f) for f in flags] if flags else [False] * n

    # operations --------------------------------------------------------------
    def txt2img(self, params: GenerateParams, progress: ProgressSink) -> ModelOutput:
        pipe = self.pipe
        w, h = self.snap_size(params.width, params.height)
        self._prepare(pipe, params, w, h)
        n = params.num_images
        cb = step_callback(progress, params.steps, sd_latent_preview, self._guidance_hook(params))
        cm = capture(pipe.unet, h // 8, w // 8, cfg=params.guidance > 1) if params.capture_attention else None
        progress.stage("denoising", f"Stable Diffusion 1.5 - {params.steps} steps at {w}x{h}")
        with torch.inference_mode(), cm or contextlib.nullcontext() as store:
            out = pipe(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt or None,
                width=w,
                height=h,
                num_inference_steps=params.steps,
                guidance_scale=params.guidance,
                num_images_per_prompt=n,
                generator=seeded_generators(params.seed, n),
                callback_on_step_end=cb,
                output_type="pil",
            )
        attention = None
        if store is not None:
            attention = [
                AttentionMaps.from_store(store, pipe.tokenizer, params.prompt, h // 8, w // 8, index=i)
                for i in range(n)
            ]
        return ModelOutput(images=list(out.images), nsfw=self._nsfw(out, n), attention=attention)

    def img2img(
        self, image: Image.Image, params: GenerateParams, strength: float, progress: ProgressSink
    ) -> ModelOutput:
        pipe = self._img2img
        w, h = _multiple_of(image.size, 8)
        self._prepare(pipe, params, w, h)
        src = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        total = max(1, int(params.steps * strength))
        progress.stage("denoising", f"SD 1.5 image-to-image, strength {strength:.2f}")
        with torch.inference_mode():
            out = pipe(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt or None,
                image=src,
                strength=strength,
                num_inference_steps=params.steps,
                guidance_scale=params.guidance,
                num_images_per_prompt=params.num_images,
                generator=seeded_generators(params.seed, params.num_images),
                callback_on_step_end=step_callback(progress, total, sd_latent_preview),
                output_type="pil",
            )
        imgs = [im.resize(image.size, Image.Resampling.LANCZOS) for im in out.images]
        return ModelOutput(images=imgs, nsfw=self._nsfw(out, len(imgs)))

    def masked(
        self,
        image: Image.Image,
        mask: Image.Image,
        params: GenerateParams,
        strength: float,
        progress: ProgressSink,
    ) -> ModelOutput:
        """Masked denoising. ``mask`` is L-mode, white = regenerate. Output keeps ``image.size``.

        The caller is responsible for pixel-space compositing of protected regions.
        """
        pipe = self._inpaint
        w, h = _multiple_of(image.size, 8)
        self._prepare(pipe, params, w, h)
        src = image.convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
        m = mask.convert("L").resize((w, h), Image.Resampling.NEAREST)
        total = max(1, int(params.steps * strength))
        progress.stage("correcting", f"SD 1.5 masked denoising, strength {strength:.2f}")
        with torch.inference_mode():
            out = pipe(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt or None,
                image=src,
                mask_image=m,
                width=w,
                height=h,
                strength=strength,
                num_inference_steps=params.steps,
                guidance_scale=params.guidance,
                num_images_per_prompt=params.num_images,
                generator=seeded_generators(params.seed, params.num_images),
                callback_on_step_end=step_callback(progress, total, sd_latent_preview),
                output_type="pil",
            )
        imgs = [im.resize(image.size, Image.Resampling.LANCZOS) for im in out.images]
        return ModelOutput(images=imgs, nsfw=self._nsfw(out, len(imgs)))

    def probe(self, image: Image.Image, prompt: str) -> AttentionMaps | None:
        if self._offload:
            raise UnsupportedOperationError("Attention probing is unavailable while SD 1.5 runs with CPU offload")
        return probe_attention(self.pipe, image, prompt)


def _multiple_of(size: tuple[int, int], m: int) -> tuple[int, int]:
    w, h = size
    return max(m, (w // m) * m), max(m, (h // m) * m)
