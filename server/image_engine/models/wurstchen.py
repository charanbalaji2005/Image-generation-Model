"""Würstchen v2: stage C prior (text -> 24x24 compressed embedding) + stage B/A decoder.

The prior and decoder are separate pipelines loaded from separate repositories,
so they can be placed on the GPU one at a time on small cards.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Any

import torch

from ..core.exceptions import UnsupportedOperationError
from ..core.memory_manager import RuntimeContext, free_memory
from .base import Capability, GenerateParams, ImageModel, ModelOutput, ProgressSink, seeded_generators, step_callback

log = logging.getLogger(__name__)

DECODER_STEPS = 12


class Wurstchen(ImageModel):
    key = "wurstchen"

    def __init__(self, store: Any) -> None:
        super().__init__(store)
        self.prior: Any = None
        self.decoder: Any = None
        self._sequential = False

    @property
    def is_loaded(self) -> bool:
        return self.prior is not None and self.decoder is not None

    def _kw(self, role: str, ctx: RuntimeContext) -> dict[str, Any]:
        kw: dict[str, Any] = {"dtype": ctx.dtype, "use_safetensors": True, "local_files_only": True}
        v = self.store.variant_for(self.key, role)
        if v:
            kw["variant"] = v
        return kw

    def load(self, ctx: RuntimeContext) -> None:
        if self.is_loaded:
            return
        from diffusers import WuerstchenDecoderPipeline, WuerstchenPriorPipeline

        self.store.require(self.key)
        prior = WuerstchenPriorPipeline.from_pretrained(
            str(self.store.repo_dir(self.key, "prior")), **self._kw("prior", ctx)
        )
        decoder = WuerstchenDecoderPipeline.from_pretrained(
            str(self.store.repo_dir(self.key, "decoder")), **self._kw("decoder", ctx)
        )
        for p in (prior, decoder):
            p.set_progress_bar_config(disable=True)
        # Below ~10 GB, keep only the active stage on the GPU.
        self._sequential = ctx.is_cuda and ctx.total_vram_gb < 10
        if not self._sequential:
            prior.to(ctx.device)
            decoder.to(ctx.device)
        self.prior, self.decoder, self.ctx = prior, decoder, ctx

    def unload(self) -> None:
        for p in (self.prior, self.decoder):
            if p is not None:
                with contextlib.suppress(Exception):
                    p.to("cpu")
        self.prior = self.decoder = None
        free_memory()

    def capabilities(self) -> set[Capability]:
        return {Capability.TXT2IMG}

    def _stage(self, active: Any, idle: Any) -> None:
        if not self._sequential:
            return
        ctx = self._require_ctx()
        idle.to("cpu")
        free_memory()
        active.to(ctx.device)

    def txt2img(self, params: GenerateParams, progress: ProgressSink) -> ModelOutput:
        if params.adapters:
            raise UnsupportedOperationError("Adapter inference for Würstchen is not enabled in this build")
        w, h = self.snap_size(params.width, params.height)
        n = params.num_images
        gens = seeded_generators(params.seed, n)
        total = params.steps + DECODER_STEPS
        progress.stage("denoising", f"Würstchen stage C prior - {params.steps} steps at {w}x{h}")
        self._stage(self.prior, self.decoder)
        with torch.inference_mode():
            emb = self.prior(
                prompt=params.prompt,
                negative_prompt=params.negative_prompt or None,
                height=h,
                width=w,
                num_inference_steps=params.steps,
                guidance_scale=params.guidance,
                num_images_per_prompt=n,
                generator=gens,
                output_type="pt",
                return_dict=False,
                callback_on_step_end=step_callback(progress, total),
            )[0]
            progress.stage("decoding", f"Würstchen stage B decoder - {DECODER_STEPS} steps")
            self._stage(self.decoder, self.prior)

            def offset_progress(pipe: Any, step: int, t: Any, kw: dict[str, Any]) -> dict[str, Any]:
                progress.check_cancelled()
                progress.step(params.steps + step + 1, total)
                return kw

            out = self.decoder(
                image_embeddings=emb,
                prompt=params.prompt,
                negative_prompt=params.negative_prompt or None,
                num_inference_steps=DECODER_STEPS,
                guidance_scale=0.0,
                generator=gens,
                output_type="pil",
                callback_on_step_end=offset_progress,
            )
        return ModelOutput(images=list(out.images), nsfw=[False] * len(out.images))
