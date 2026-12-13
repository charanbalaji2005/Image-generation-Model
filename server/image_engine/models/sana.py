"""Sana 0.6B: linear-attention DiT with a 32x deep-compression autoencoder (flow matching)."""

from __future__ import annotations

import inspect
import re
from typing import Any

import torch

from ..core.memory_manager import RuntimeContext
from .base import Capability, GenerateParams, ProgressSink, step_callback
from .transformer_base import TwoPhaseTransformerModel


class Sana(TwoPhaseTransformerModel):
    key = "sana"
    max_sequence_length = 300

    def _pipeline_cls(self) -> Any:
        from diffusers import SanaPipeline

        return SanaPipeline

    def _encode_extra(self) -> dict[str, Any]:
        # Match exactly what SanaPipeline.__call__ would use, so cached embeddings are equivalent.
        default = inspect.signature(self._pipeline_cls().__call__).parameters["complex_human_instruction"].default
        return {"complex_human_instruction": default}

    def _after_load(self, pipe: Any, ctx: RuntimeContext) -> None:
        # DC-AE decodes more reliably in bf16 than fp16 (fp16 can overflow).
        if ctx.is_cuda and ctx.bf16:
            pipe.vae.to(torch.bfloat16)

    def capabilities(self) -> set[Capability]:
        caps = {Capability.TXT2IMG}
        if hasattr(self._pipeline_cls(), "load_lora_weights"):
            caps.add(Capability.LORA)
        return caps

    def _run(
        self, pipe: Any, params: GenerateParams, w: int, h: int, embeds: dict[str, torch.Tensor], progress: ProgressSink
    ) -> Any:
        if params.adapters:
            names = []
            for a in params.adapters:
                aid = re.sub(r"\W", "_", a.name)[:64]
                if aid not in self._loaded_adapters:
                    pipe.load_lora_weights(str(a.path), adapter_name=aid)
                    self._loaded_adapters.add(aid)
                names.append(aid)
            pipe.enable_lora()
            pipe.set_adapters(names, adapter_weights=[a.weight for a in params.adapters])
        elif self._loaded_adapters:
            pipe.disable_lora()
        kw = self.common_call_kwargs(params, w, h, embeds)
        return pipe(**kw, callback_on_step_end=step_callback(progress, params.steps))
