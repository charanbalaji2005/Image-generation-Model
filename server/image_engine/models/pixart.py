"""PixArt-Alpha: DiT conditioned on T5-XXL, used for composition-heavy alternatives."""

from __future__ import annotations

from typing import Any

import torch

from ..core.exceptions import UnsupportedOperationError
from ..generation.schedulers import make_scheduler
from .base import Capability, GenerateParams, ProgressSink
from .transformer_base import TwoPhaseTransformerModel


class PixArtAlpha(TwoPhaseTransformerModel):
    key = "pixart"
    max_sequence_length = 120

    def _pipeline_cls(self) -> Any:
        from diffusers import PixArtAlphaPipeline

        return PixArtAlphaPipeline

    def capabilities(self) -> set[Capability]:
        return {Capability.TXT2IMG}

    def _run(
        self, pipe: Any, params: GenerateParams, w: int, h: int, embeds: dict[str, torch.Tensor], progress: ProgressSink
    ) -> Any:
        if params.adapters:
            raise UnsupportedOperationError(
                "Diffusers has no LoRA loader for PixArt-Alpha; adapters are SD 1.5/Sana only"
            )
        sched = make_scheduler("pixart", params.scheduler, self._sched_config)
        if sched is not None:
            pipe.scheduler = sched
        total = params.steps

        # PixArt still uses the legacy callback(step, timestep, latents) interface.
        def cb(step: int, _t: Any, _latents: torch.Tensor) -> None:
            progress.check_cancelled()
            progress.step(step + 1, total)

        kw = self.common_call_kwargs(params, w, h, embeds)
        return pipe(**kw, callback=cb, callback_steps=1)
