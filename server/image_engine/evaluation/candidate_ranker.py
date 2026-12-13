"""Candidate scoring and ranking."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from ..core.exceptions import UnsupportedOperationError
from ..generation.attention import AttentionMaps
from ..models.base import GenerateParams, ProgressSink
from .quality_metrics import QualityReport, attach_prompt_coverage, measure

log = logging.getLogger(__name__)


@dataclass
class Candidate:
    image: Image.Image
    model: str
    seed: int
    params: GenerateParams
    nsfw: bool = False
    seconds: float = 0.0
    attention: AttentionMaps | None = None
    report: QualityReport | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return -1.0 if self.report is None else self.report.rank_score


class Evaluator:
    """Scores images. ``probe`` (SD 1.5 attention probe) is optional and injected."""

    def __init__(self, probe: Callable[[Image.Image, str], AttentionMaps | None] | None = None) -> None:
        self.probe = probe

    def evaluate(self, candidates: list[Candidate], prompt: str, use_attention: bool, progress: ProgressSink) -> None:
        for c in candidates:
            progress.check_cancelled()
            rep = measure(c.image)
            if use_attention:
                maps = c.attention
                if maps is None and self.probe is not None:
                    try:
                        maps = self.probe(c.image, prompt)
                    except UnsupportedOperationError as exc:
                        log.info("attention probe skipped: %s", exc)
                if maps is not None:
                    attach_prompt_coverage(rep, maps.report())
            if c.nsfw:
                rep.flags.append("content_filter")
                rep.rank_score = -1.0
            c.report = rep

    @staticmethod
    def rank(candidates: list[Candidate]) -> list[Candidate]:
        return sorted(candidates, key=lambda c: c.score, reverse=True)
