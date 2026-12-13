"""LoRA adapter registry with architecture compatibility checks.

Compatibility is decided from the safetensors header only (tensor names and
shapes); no tensor data is loaded and nothing is unpickled.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .exceptions import AdapterIncompatibleError, InvalidRequestError

MAX_ADAPTER_BYTES = 1 << 30
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}$")


@dataclass
class AdapterInfo:
    name: str
    architecture: str  # sd15 | sana
    confidence: str  # high | medium
    tensors: int
    rank: int | None
    size_bytes: int
    added_at: str
    detail: str


def read_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise AdapterIncompatibleError("not a safetensors file")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > 100 * 1024 * 1024:
            raise AdapterIncompatibleError("invalid safetensors header")
        try:
            return json.loads(f.read(n))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AdapterIncompatibleError("invalid safetensors header") from exc


def classify(header: dict[str, Any]) -> tuple[str, str, int | None, str]:
    keys = [k for k in header if k != "__metadata__"]
    if not keys:
        raise AdapterIncompatibleError("adapter contains no tensors")
    if not any(("lora" in k.lower()) for k in keys):
        raise AdapterIncompatibleError("no LoRA tensors found (expected lora_down/lora_up or lora_A/lora_B keys)")
    joined = "\n".join(keys)
    if "lora_te2_" in joined or "text_encoder_2" in joined:
        raise AdapterIncompatibleError("this is an SDXL adapter; only SD 1.5 and Sana adapters are supported")
    rank = None
    for k in keys:
        if re.search(r"(lora_down|lora_A)\.weight$", k):
            rank = int(header[k]["shape"][0])
            break
    is_unet = any(k.startswith(("lora_unet_", "unet.")) or "down_blocks" in k for k in keys)
    if is_unet:
        for k in keys:
            if "attn2" in k and "to_k" in k and re.search(r"(lora_down|lora_A)\.weight$", k):
                ctx_dim = int(header[k]["shape"][1])
                if ctx_dim == 768:
                    return "sd15", "high", rank, "UNet cross-attention context dim 768 (SD 1.x)"
                if ctx_dim == 1024:
                    raise AdapterIncompatibleError("context dim 1024: this is an SD 2.x adapter")
                if ctx_dim == 2048:
                    raise AdapterIncompatibleError("context dim 2048: this is an SDXL adapter")
                raise AdapterIncompatibleError(f"unrecognised UNet context dim {ctx_dim}")
        return "sd15", "medium", rank, "UNet keys without cross-attention tensors; assumed SD 1.x"
    if any(k.startswith(("transformer.", "lora_transformer_")) for k in keys):
        if any(("conv_inverted" in k or "conv_depth" in k or "linear_attn" in k) for k in keys):
            return "sana", "high", rank, "Sana linear-attention block keys"
        return "sana", "medium", rank, "DiT transformer keys; assumed Sana (PixArt has no LoRA loader)"
    raise AdapterIncompatibleError("could not identify the base architecture of this adapter")


class AdapterRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _paths(self, name: str) -> tuple[Path, Path]:
        if not _NAME.match(name):
            raise InvalidRequestError("adapter names may use letters, digits, space, dot, dash and underscore")
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        return self.root / f"{safe}.safetensors", self.root / f"{safe}.json"

    def list(self) -> list[AdapterInfo]:
        out = []
        for j in sorted(self.root.glob("*.json")):
            try:
                out.append(AdapterInfo(**json.loads(j.read_text(encoding="utf-8"))))
            except (TypeError, json.JSONDecodeError):
                continue
        return out

    def add(self, name: str, data_path: Path) -> AdapterInfo:
        size = data_path.stat().st_size
        if size > MAX_ADAPTER_BYTES:
            raise InvalidRequestError("adapter larger than 1 GB")
        arch, conf, rank, detail = classify(read_header(data_path))
        weights, meta = self._paths(name)
        hdr = read_header(data_path)
        info = AdapterInfo(
            name,
            arch,
            conf,
            len([k for k in hdr if k != "__metadata__"]),
            rank,
            size,
            datetime.now(UTC).isoformat(),
            detail,
        )
        data_path.replace(weights)
        meta.write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
        return info

    def get(self, name: str) -> tuple[AdapterInfo, Path]:
        weights, meta = self._paths(name)
        if not meta.exists() or not weights.exists():
            raise InvalidRequestError(f"adapter '{name}' not found")
        return AdapterInfo(**json.loads(meta.read_text(encoding="utf-8"))), weights

    def delete(self, name: str) -> None:
        for p in self._paths(name):
            p.unlink(missing_ok=True)
