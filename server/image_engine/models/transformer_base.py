"""Shared two-phase loader for the T5/Gemma-conditioned transformers (Sana, PixArt-Alpha).

Their text encoders are far larger than their denoisers (Gemma-2 2B for Sana,
T5-v1.1-XXL for PixArt). On a 6 GB GPU they cannot share VRAM with the
transformer, so:

1. the text encoder is loaded on its own (GPU when it fits, otherwise CPU in bf16),
   the prompt is encoded, the embeddings are cached on disk, and the encoder is freed;
2. the denoising pipeline is loaded with ``text_encoder=None`` and run on the
   cached embeddings.
"""

from __future__ import annotations

import contextlib
import logging
from abc import abstractmethod
from typing import Any

import torch

from ..core.memory_manager import RuntimeContext, free_memory
from .base import EmbeddingCache, GenerateParams, ImageModel, ModelOutput, ProgressSink, seeded_generators

log = logging.getLogger(__name__)


class TwoPhaseTransformerModel(ImageModel):
    max_sequence_length: int = 120

    def __init__(self, store: Any) -> None:
        super().__init__(store)
        self.pipe: Any = None
        self._sched_config: Any = None
        self._offload = False
        self._loaded_adapters: set[str] = set()

    @abstractmethod
    def _pipeline_cls(self) -> Any: ...

    @abstractmethod
    def _run(
        self, pipe: Any, params: GenerateParams, w: int, h: int, embeds: dict[str, torch.Tensor], progress: ProgressSink
    ) -> Any: ...

    def _encode_extra(self) -> dict[str, Any]:
        return {}

    def _after_load(self, pipe: Any, ctx: RuntimeContext) -> None:
        return None

    @property
    def is_loaded(self) -> bool:
        return self.pipe is not None

    def _load_kwargs(self, ctx: RuntimeContext, dtype: torch.dtype) -> dict[str, Any]:
        kw: dict[str, Any] = {"dtype": dtype, "use_safetensors": True, "local_files_only": True}
        variant = self.store.variant_for(self.key, "main")
        if variant:
            kw["variant"] = variant
        return kw

    def load(self, ctx: RuntimeContext) -> None:
        if self.pipe is not None:
            return
        self.store.require(self.key)
        path = self.store.repo_dir(self.key, "main")
        cls = self._pipeline_cls()
        pipe = cls.from_pretrained(str(path), text_encoder=None, **self._load_kwargs(ctx, ctx.dtype))
        pipe.set_progress_bar_config(disable=True)
        self._sched_config = pipe.scheduler.config
        self._offload = ctx.is_cuda and ctx.total_vram_gb < 4.5
        if self._offload:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to(ctx.device)
        self._after_load(pipe, ctx)
        self.pipe = pipe
        self.ctx = ctx

    def unload(self) -> None:
        if self.pipe is not None:
            with contextlib.suppress(Exception):
                self.pipe.maybe_free_model_hooks()
        self.pipe = None
        self._loaded_adapters.clear()
        free_memory()

    # phase 1 -------------------------------------------------------------------
    def encode(self, params: GenerateParams, progress: ProgressSink) -> dict[str, torch.Tensor]:
        ctx = self._require_ctx()
        cfg = params.guidance > 1.0
        cache = EmbeddingCache(ctx.cache_dir)
        key = cache.key(
            model=self.key,
            commit=self.commit(),
            prompt=params.prompt,
            negative=params.negative_prompt,
            cfg=cfg,
            max_len=self.max_sequence_length,
        )
        cached = cache.get(key)
        if cached is not None:
            progress.stage("encoding_prompt", "Using cached text embeddings")
            return cached
        te_device = ctx.text_encoder_device
        te_dtype = torch.bfloat16 if (te_device == "cpu" or ctx.bf16) else torch.float16
        progress.stage("encoding_prompt", f"Loading text encoder on {te_device.upper()} (one-off, then cached)")
        path = self.store.repo_dir(self.key, "main")
        cls = self._pipeline_cls()
        te_pipe = cls.from_pretrained(str(path), transformer=None, vae=None, **self._load_kwargs(ctx, te_dtype))
        try:
            te_pipe.text_encoder.to(te_device)
            progress.check_cancelled()
            with torch.inference_mode():
                pe, pm, ne, nm = te_pipe.encode_prompt(
                    params.prompt,
                    do_classifier_free_guidance=cfg,
                    negative_prompt=params.negative_prompt or "",
                    num_images_per_prompt=1,
                    device=torch.device(te_device),
                    max_sequence_length=self.max_sequence_length,
                    **self._encode_extra(),
                )
            tensors = {"prompt_embeds": pe, "prompt_attention_mask": pm}
            if cfg and ne is not None:
                tensors.update(negative_prompt_embeds=ne, negative_prompt_attention_mask=nm)
            tensors = {k: v.detach().to("cpu") for k, v in tensors.items()}
        finally:
            del te_pipe
            free_memory()
        cache.put(key, tensors)
        return tensors

    # phase 2 -------------------------------------------------------------------
    def txt2img(self, params: GenerateParams, progress: ProgressSink) -> ModelOutput:
        embeds = self.encode(params, progress)
        pipe = self.pipe
        w, h = self.snap_size(params.width, params.height)
        dev = pipe._execution_device
        dtype = pipe.transformer.dtype
        moved: dict[str, torch.Tensor] = {}
        for k, v in embeds.items():
            moved[k] = v.to(device=dev, dtype=dtype) if v.is_floating_point() else v.to(device=dev)
        progress.stage("denoising", f"{self.spec.display_name} - {params.steps} steps at {w}x{h}")
        with torch.inference_mode():
            out = self._run(pipe, params, w, h, moved, progress)
        return ModelOutput(images=list(out.images), nsfw=[False] * len(out.images))

    @staticmethod
    def common_call_kwargs(params: GenerateParams, w: int, h: int, embeds: dict[str, torch.Tensor]) -> dict[str, Any]:
        return {
            "prompt": None,
            "negative_prompt": None,
            "width": w,
            "height": h,
            "num_inference_steps": params.steps,
            "guidance_scale": params.guidance,
            "num_images_per_prompt": params.num_images,
            "generator": seeded_generators(params.seed, params.num_images),
            "output_type": "pil",
            **embeds,
        }
