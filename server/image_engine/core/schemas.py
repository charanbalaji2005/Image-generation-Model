"""Request models shared by the API, CLI and orchestrator."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .configuration import GenerationMode

ModelChoice = Literal["auto", "sd15", "sana", "pixart", "wurstchen"]
DEFAULT_NEGATIVE = "lowres, blurry, jpeg artifacts, deformed, bad anatomy, extra fingers, watermark, signature"


class AdapterSelection(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    weight: float = Field(default=0.8, ge=-2.0, le=2.0)


class GenerationRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    use_default_negative: bool = True
    model: ModelChoice = "auto"
    mode: GenerationMode = GenerationMode.BALANCED
    aspect_ratio: str | None = "1:1"
    width: int | None = Field(default=None, ge=128, le=4096)
    height: int | None = Field(default=None, ge=128, le=4096)
    output_long_side: int | None = Field(default=None, ge=256, le=4096)
    num_images: int = Field(default=1, ge=1, le=4)
    steps: int | None = Field(default=None, ge=1, le=150)
    guidance: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    scheduler: str = "default"
    guidance_schedule: Literal["constant", "linear_decay"] = "constant"
    adapters: list[AdapterSelection] = Field(default_factory=list, max_length=4)
    correction_iterations: int | None = Field(default=None, ge=0, le=10)
    reference_image_id: str | None = None
    reference_strength: float = Field(default=0.5, ge=0.05, le=0.95)

    @field_validator("aspect_ratio")
    @classmethod
    def _aspect(cls, v: str | None) -> str | None:
        if v is None:
            return v
        if not re.fullmatch(r"\d{1,2}:\d{1,2}", v):
            raise ValueError("aspect_ratio must look like 16:9")
        a, b = (int(x) for x in v.split(":"))
        if a == 0 or b == 0 or not (0.2 <= a / b <= 5):
            raise ValueError("aspect ratio out of range")
        return v

    def aspect(self) -> float:
        if self.width and self.height:
            return self.width / self.height
        if self.aspect_ratio:
            a, b = (int(x) for x in self.aspect_ratio.split(":"))
            return a / b
        return 1.0


class EditRequest(BaseModel):
    image_id: str
    instruction: str = Field(default="", max_length=500)
    region_prompt: str | None = Field(default=None, max_length=1000)
    context_prompt: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    strength: float | None = Field(default=None, ge=0.05, le=1.0)
    steps: int | None = Field(default=None, ge=1, le=150)
    guidance: float | None = Field(default=None, ge=0.0, le=30.0)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    scheduler: str = "default"
    adapters: list[AdapterSelection] = Field(default_factory=list, max_length=4)


class CorrectRequest(BaseModel):
    image_id: str
    prompt: str = Field(default="", max_length=2000)
    negative_prompt: str = Field(default="", max_length=2000)
    iterations: int = Field(default=3, ge=1, le=10)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
