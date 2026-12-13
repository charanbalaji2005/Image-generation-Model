"""Closed-loop correction with candidate rollback.

Each iteration picks one strategy, produces a candidate, scores it and keeps it
only if it beats the current best by ``min_improvement`` while leaving protected
pixels intact. The best image is never lost, and the loop is bounded by
iterations, wall-clock time and consecutive failures.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import torch
from PIL import Image

from ..core.exceptions import GenerationCancelledError, InsufficientResourcesError
from ..core.memory_manager import free_memory
from ..evaluation.candidate_ranker import Candidate, Evaluator
from ..evaluation.quality_metrics import QualityReport, localize_defects, region_preservation
from ..models.base import GenerateParams, ImageModel, ProgressSink
from ..models.stable_diffusion import StableDiffusion15
from . import masks as M
from .masked_denoising import regional_regenerate

log = logging.getLogger(__name__)


@dataclass
class CorrectionStep:
    iteration: int
    strategy: str
    model: str
    strength: float | None
    region_fraction: float | None
    score_before: float
    score_after: float | None
    preserved_ssim: float | None
    accepted: bool
    reason: str
    seconds: float
    image_id: str | None = None


@dataclass
class CorrectionResult:
    image: Image.Image
    report: QualityReport
    model: str
    steps: list[CorrectionStep] = field(default_factory=list)
    stop_reason: str = ""

    def summary(self) -> dict[str, Any]:
        return {
            "stop_reason": self.stop_reason,
            "final_score": self.report.rank_score,
            "steps": [asdict(s) for s in self.steps],
            "score_progression": [self.steps[0].score_before] + [s.score_after for s in self.steps if s.accepted]
            if self.steps
            else [self.report.rank_score],
        }


class CorrectionEngine:
    def __init__(
        self,
        activate: Callable[[str], ImageModel],
        installed: Callable[[], set[str]],
        evaluator: Evaluator,
        *,
        target: float,
        min_improvement: float,
        time_budget_s: float,
        save_intermediate: Callable[[Image.Image, dict[str, Any]], str] | None = None,
    ) -> None:
        self.activate = activate
        self.installed = installed
        self.evaluator = evaluator
        self.target = target
        self.min_improvement = min_improvement
        self.time_budget_s = time_budget_s
        self.save_intermediate = save_intermediate

    def _score(
        self, img: Image.Image, params: GenerateParams, model: str, use_attention: bool, progress: ProgressSink
    ) -> QualityReport:
        c = Candidate(image=img, model=model, seed=params.seed, params=params)
        self.evaluator.evaluate([c], params.prompt, use_attention, progress)
        assert c.report is not None
        return c.report

    def run(
        self,
        image: Image.Image,
        report: QualityReport,
        base: GenerateParams,
        source_model: str,
        progress: ProgressSink,
        *,
        max_iterations: int,
        fallback_models: Sequence[str],
        user_mask: np.ndarray | None = None,
        use_attention: bool = False,
    ) -> CorrectionResult:
        res = CorrectionResult(image=image, report=report, model=source_model)
        t0 = time.perf_counter()
        fails = 0
        tried_alt = {source_model}
        has_sd = "sd15" in self.installed()
        for it in range(1, max_iterations + 1):
            if user_mask is None and res.report.rank_score >= self.target:
                res.stop_reason = "quality_target_reached"
                return res
            if time.perf_counter() - t0 > self.time_budget_s:
                res.stop_reason = "time_budget_exceeded"
                return res
            progress.check_cancelled()
            strategy, mask, strength = self._choose(res, user_mask, has_sd, fallback_models, tried_alt, it)
            if strategy == "none":
                res.stop_reason = "no_applicable_strategy"
                return res
            progress.stage(
                "correcting", f"Correction {it}/{max_iterations}: {strategy}", iteration=it, strategy=strategy
            )
            ts = time.perf_counter()
            p = replace(base, seed=base.seed + 1000 * it, num_images=1, capture_attention=False)
            try:
                cand_img, cand_model = self._execute(strategy, res.image, mask, p, strength, progress)
            except torch.OutOfMemoryError:
                free_memory()
                res.steps.append(
                    CorrectionStep(
                        it,
                        strategy,
                        "-",
                        strength,
                        None,
                        res.report.rank_score,
                        None,
                        None,
                        False,
                        "out of GPU memory",
                        time.perf_counter() - ts,
                    )
                )
                res.stop_reason = "insufficient_memory"
                return res
            except (GenerationCancelledError, InsufficientResourcesError):
                raise
            if strategy.startswith("alternative:"):
                tried_alt.add(cand_model)
            rep = self._score(cand_img, p, cand_model, use_attention, progress)
            preserved = None
            region_frac = None
            if mask is not None and cand_img.size == res.image.size:
                region_frac = float((mask > 0).mean())
                preserved = region_preservation(res.image, cand_img, M.dilate(mask, 40))
            gain = rep.rank_score - res.report.rank_score
            ok_preserve = preserved is None or preserved >= 0.97
            accepted = gain > self.min_improvement and ok_preserve
            reason = (
                f"score +{gain:.3f}"
                if accepted
                else ("protected region changed" if not ok_preserve else f"no meaningful improvement ({gain:+.3f})")
            )
            image_id = None
            if self.save_intermediate is not None:
                image_id = self.save_intermediate(
                    cand_img, {"kind": "correction", "iteration": it, "strategy": strategy, "accepted": accepted}
                )
            res.steps.append(
                CorrectionStep(
                    it,
                    strategy,
                    cand_model,
                    strength,
                    region_frac,
                    res.report.rank_score,
                    rep.rank_score,
                    preserved,
                    accepted,
                    reason,
                    time.perf_counter() - ts,
                    image_id,
                )
            )
            if accepted:
                res.image, res.report, res.model = cand_img, rep, cand_model
                fails = 0
            else:
                fails += 1
                if fails >= 2:
                    res.stop_reason = "no_meaningful_improvement"
                    return res
        res.stop_reason = "max_iterations_reached"
        return res

    def _choose(
        self,
        res: CorrectionResult,
        user_mask: np.ndarray | None,
        has_sd: bool,
        fallback: Sequence[str],
        tried: set[str],
        it: int,
    ) -> tuple[str, np.ndarray | None, float | None]:
        if user_mask is not None:
            if not has_sd:
                return "none", None, None
            return "masked_user", user_mask, min(0.75, 0.45 + 0.1 * (it - 1))
        dm = localize_defects(res.image)
        localized = 0 < dm.tiles_flagged <= dm.tiles_total // 2
        if has_sd and localized and dm.severity > 0.05:
            return "masked_auto", dm.mask, round(0.3 + 0.4 * dm.severity, 3)
        global_issue = bool({"blurry", "noisy", "blank_image"} & set(res.report.flags)) or bool(res.report.weak_words)
        alt = next((m for m in fallback if m not in tried and m in self.installed()), None)
        if alt and (global_issue or not has_sd):
            return f"alternative:{alt}", None, None
        if has_sd:
            return "refine_global", None, 0.3
        if alt:
            return f"alternative:{alt}", None, None
        return "none", None, None

    def _execute(
        self,
        strategy: str,
        image: Image.Image,
        mask: np.ndarray | None,
        p: GenerateParams,
        strength: float | None,
        progress: ProgressSink,
    ) -> tuple[Image.Image, str]:
        if strategy.startswith("alternative:"):
            key = strategy.split(":", 1)[1]
            model = self.activate(key)
            w, h = (
                model.snap_size(*image.size)
                if max(image.size) >= model.spec.min_resolution
                else model.native_size_for(image.width / image.height)
            )
            spec = model.spec
            q = replace(
                p,
                width=w,
                height=h,
                steps=spec.default_steps,
                guidance=spec.default_guidance,
                scheduler="default",
                adapters=[],
            )
            out = model.txt2img(q, progress).images[0]
            return out.resize(image.size, Image.Resampling.LANCZOS), key
        sd = self.activate("sd15")
        assert isinstance(sd, StableDiffusion15)
        q = replace(p, adapters=p.adapters if p.adapters else [])
        if strategy in ("masked_user", "masked_auto"):
            assert mask is not None and strength is not None
            return regional_regenerate(sd, image, mask, q, strength, progress), "sd15"
        assert strength is not None
        work = image
        if max(image.size) > 768:
            s = 768 / max(image.size)
            work = image.resize((int(image.width * s), int(image.height * s)), Image.Resampling.LANCZOS)
        out = sd.img2img(work, q, strength, progress).images[0]
        return out.resize(image.size, Image.Resampling.LANCZOS), "sd15"
