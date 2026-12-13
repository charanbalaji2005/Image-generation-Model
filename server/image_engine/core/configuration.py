"""Validated engine configuration.

All settings can be overridden with environment variables prefixed ``ACIGE_``
(for example ``ACIGE_HOME=/data/acige`` or ``ACIGE_PORT=9000``).
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GenerationMode(StrEnum):
    FAST = "fast"
    BALANCED = "balanced"
    QUALITY = "quality"
    ULTRA = "ultra"
    RESEARCH = "research"


class ModePolicy(BaseModel):
    """What each generation mode is allowed to spend."""

    candidates: int = Field(ge=1, le=8)
    max_models: int = Field(ge=1, le=4)
    correction_iterations: int = Field(ge=0, le=10)
    step_scale: float = Field(gt=0.1, le=2.0)
    hires_refine: bool = False
    keep_intermediates: bool = False


MODE_POLICIES: dict[GenerationMode, ModePolicy] = {
    GenerationMode.FAST: ModePolicy(candidates=1, max_models=1, correction_iterations=0, step_scale=0.6),
    GenerationMode.BALANCED: ModePolicy(candidates=1, max_models=1, correction_iterations=1, step_scale=1.0),
    GenerationMode.QUALITY: ModePolicy(candidates=3, max_models=2, correction_iterations=3, step_scale=1.0),
    GenerationMode.ULTRA: ModePolicy(
        candidates=3, max_models=2, correction_iterations=3, step_scale=1.15, hires_refine=True
    ),
    GenerationMode.RESEARCH: ModePolicy(
        candidates=4, max_models=4, correction_iterations=3, step_scale=1.0, keep_intermediates=True
    ),
}


class EngineSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="ACIGE_", env_file=".env", extra="ignore")

    home: Path = Field(default_factory=lambda: Path.home() / ".acige")
    device: str = "auto"  # auto | cuda | cpu
    # Below this much total VRAM, pipelines use model CPU offload instead of full GPU residency.
    low_vram_threshold_gb: float = 7.5
    # Text encoders of Sana (Gemma-2 2B) and PixArt (T5-XXL) are large. "auto" puts them on the GPU
    # only when enough VRAM is free, otherwise they run on the CPU and their embeddings are cached.
    text_encoder_device: str = "auto"
    sd15_safety_checker: bool = True
    allow_remote_code: bool = False

    max_correction_iterations: int = Field(default=3, ge=0, le=10)
    correction_time_budget_s: float = Field(default=300.0, gt=0)
    quality_target: float = Field(default=0.70, ge=0, le=1)
    min_improvement: float = Field(default=0.01, ge=0, le=1)

    host: str = "0.0.0.0"
    port: int = 8765
    pairing_code_ttl_s: int = 600

    @field_validator("device")
    @classmethod
    def _device(cls, v: str) -> str:
        if v not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be auto, cuda or cpu")
        return v

    @field_validator("text_encoder_device")
    @classmethod
    def _te_device(cls, v: str) -> str:
        if v not in {"auto", "cuda", "cpu"}:
            raise ValueError("text_encoder_device must be auto, cuda or cpu")
        return v

    @property
    def models_dir(self) -> Path:
        return self.home / "models"

    @property
    def outputs_dir(self) -> Path:
        return self.home / "outputs"

    @property
    def adapters_dir(self) -> Path:
        return self.home / "adapters"

    @property
    def state_dir(self) -> Path:
        return self.home / "state"

    @property
    def cache_dir(self) -> Path:
        return self.home / "cache"

    def ensure_dirs(self) -> None:
        for d in (self.models_dir, self.outputs_dir, self.adapters_dir, self.state_dir, self.cache_dir):
            d.mkdir(parents=True, exist_ok=True)
