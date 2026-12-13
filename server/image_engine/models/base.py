"""Abstract model interface shared by the four architecture adapters."""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol

import torch
from PIL import Image

from ..core.exceptions import GenerationCancelledError, UnsupportedOperationError
from ..core.memory_manager import RuntimeContext
from ..core.model_registry import MODEL_SPECS, ModelKey, ModelSpec, ModelStore

log = logging.getLogger(__name__)


class Capability(StrEnum):
    TXT2IMG = "txt2img"
    IMG2IMG = "img2img"
    MASKED = "masked"
    LORA = "lora"
    ATTENTION = "attention_maps"


class ProgressSink(Protocol):
    def stage(self, stage: str, message: str = "", **data: Any) -> None: ...

    def step(self, step: int, total: int, preview: Image.Image | None = None) -> None: ...

    def check_cancelled(self) -> None: ...


class NullProgress:
    def stage(self, stage: str, message: str = "", **data: Any) -> None:
        log.debug("stage %s %s", stage, message)

    def step(self, step: int, total: int, preview: Image.Image | None = None) -> None:
        return None

    def check_cancelled(self) -> None:
        return None


@dataclass
class AdapterRef:
    name: str
    path: Path
    weight: float = 1.0


@dataclass
class GenerateParams:
    prompt: str
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 28
    guidance: float = 7.0
    seed: int = 0
    num_images: int = 1
    scheduler: str = "default"
    guidance_schedule: str = "constant"  # constant | linear_decay (SD 1.5 only)
    adapters: list[AdapterRef] = field(default_factory=list)
    capture_attention: bool = False


@dataclass
class ModelOutput:
    images: list[Image.Image]
    nsfw: list[bool]
    attention: Any | None = None  # generation.attention.AttentionMaps for SD 1.5


def seeded_generators(seed: int, n: int) -> list[torch.Generator]:
    # CPU generators make seeds reproducible across GPUs and CPU.
    return [torch.Generator(device="cpu").manual_seed(int(seed) + i) for i in range(n)]


def step_callback(
    progress: ProgressSink,
    total: int,
    preview_fn: Callable[[torch.Tensor], Image.Image | None] | None = None,
    on_step: Callable[[Any, int, dict[str, Any]], None] | None = None,
    preview_every: int = 5,
) -> Callable[..., dict[str, Any]]:
    """Build a ``callback_on_step_end`` that reports real steps and honours cancellation."""

    def cb(pipe: Any, step: int, timestep: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        progress.check_cancelled()
        if on_step is not None:
            on_step(pipe, step, kwargs)
        preview = None
        if preview_fn is not None and "latents" in kwargs and (step + 1) % preview_every == 0:
            try:
                preview = preview_fn(kwargs["latents"])
            except Exception:  # preview is best-effort only
                preview = None
        progress.step(step + 1, total, preview)
        return kwargs

    return cb


class EmbeddingCache:
    """Disk cache for native text embeddings (Sana, PixArt), keyed by model commit + inputs."""

    def __init__(self, root: Path) -> None:
        self.root = root / "embeddings"
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(**parts: Any) -> str:
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:40]

    def get(self, key: str) -> dict[str, torch.Tensor] | None:
        from safetensors.torch import load_file

        p = self.root / f"{key}.safetensors"
        if not p.exists():
            return None
        try:
            return load_file(str(p))
        except Exception:
            p.unlink(missing_ok=True)
            return None

    def put(self, key: str, tensors: dict[str, torch.Tensor]) -> None:
        from safetensors.torch import save_file

        save_file(
            {k: v.detach().to("cpu").contiguous() for k, v in tensors.items()}, str(self.root / f"{key}.safetensors")
        )


class ImageModel(ABC):
    key: ModelKey

    def __init__(self, store: ModelStore) -> None:
        self.store = store
        self.spec: ModelSpec = MODEL_SPECS[self.key]
        self.ctx: RuntimeContext | None = None

    # lifecycle ---------------------------------------------------------------
    @property
    @abstractmethod
    def is_loaded(self) -> bool: ...

    @abstractmethod
    def load(self, ctx: RuntimeContext) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    def is_installed(self) -> bool:
        return self.store.is_installed(self.key)

    def commit(self) -> str:
        lock = self.store.read_lock(self.key) or {}
        return ",".join(r.get("commit", "?") for r in lock.get("repos", []))

    # capabilities ------------------------------------------------------------
    def capabilities(self) -> set[Capability]:
        return {Capability(c) for c in self.spec.capabilities if c in Capability._value2member_map_}

    def supports(self, cap: Capability) -> bool:
        return cap in self.capabilities()

    def snap_size(self, width: int, height: int) -> tuple[int, int]:
        m = self.spec.resolution_multiple
        lo, hi = self.spec.min_resolution, self.spec.max_native_resolution

        def snap(v: int) -> int:
            v = max(lo, min(hi, int(v)))
            return max(m, round(v / m) * m)

        return snap(width), snap(height)

    def native_size_for(self, aspect: float) -> tuple[int, int]:
        """Native-resolution size at the requested aspect ratio (same pixel count as native square)."""
        n = self.spec.native_resolution
        w = n * aspect**0.5
        h = n / aspect**0.5
        return self.snap_size(int(w), int(h))

    # operations --------------------------------------------------------------
    @abstractmethod
    def txt2img(self, params: GenerateParams, progress: ProgressSink) -> ModelOutput: ...

    def img2img(
        self, image: Image.Image, params: GenerateParams, strength: float, progress: ProgressSink
    ) -> ModelOutput:
        raise UnsupportedOperationError(f"{self.spec.display_name} has no image-to-image pipeline in this engine")

    def masked(
        self,
        image: Image.Image,
        mask: Image.Image,
        params: GenerateParams,
        strength: float,
        progress: ProgressSink,
    ) -> ModelOutput:
        raise UnsupportedOperationError(f"{self.spec.display_name} does not support masked denoising")

    def _require_ctx(self) -> RuntimeContext:
        if self.ctx is None:
            raise RuntimeError(f"{self.key} used before load()")
        return self.ctx

    def _check_cancel(self, progress: ProgressSink) -> None:
        try:
            progress.check_cancelled()
        except GenerationCancelledError:
            raise
