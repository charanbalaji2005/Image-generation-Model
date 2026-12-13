"""Output image storage: PNG plus a JSON sidecar with full generation metadata."""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, PngImagePlugin

from .exceptions import InvalidRequestError

_ID = re.compile(r"^[a-f0-9]{32}$")


class ImageStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _check(self, image_id: str) -> str:
        if not _ID.match(image_id):
            raise InvalidRequestError("invalid image id")
        return image_id

    def path(self, image_id: str) -> Path:
        return self.root / f"{self._check(image_id)}.png"

    def meta_path(self, image_id: str) -> Path:
        return self.root / f"{self._check(image_id)}.json"

    def save(self, img: Image.Image, meta: dict[str, Any]) -> str:
        """Save ``img`` and its metadata. ``meta`` is updated in place with ``width`` and ``height``."""
        image_id = uuid.uuid4().hex
        meta.update(width=img.width, height=img.height)
        info = PngImagePlugin.PngInfo()
        info.add_text(
            "acige",
            json.dumps(
                {
                    k: meta.get(k)
                    for k in ("prompt", "negative_prompt", "model", "seed", "steps", "guidance", "scheduler")
                }
            ),
        )
        out = img if img.mode == "RGBA" else img.convert("RGB")
        out.save(self.path(image_id), pnginfo=info)
        self.meta_path(image_id).write_text(
            json.dumps({**meta, "id": image_id}, indent=2, default=str), encoding="utf-8"
        )
        return image_id

    def load(self, image_id: str) -> Image.Image:
        p = self.path(image_id)
        if not p.exists():
            raise InvalidRequestError(f"image {image_id} not found")
        with Image.open(p) as im:
            return im.convert("RGB")

    def meta(self, image_id: str) -> dict[str, Any]:
        p = self.meta_path(image_id)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def import_image(self, img: Image.Image, meta: dict[str, Any] | None = None) -> str:
        return self.save(img, {"source": "upload", **(meta or {})})

    def delete(self, image_id: str) -> None:
        self.path(image_id).unlink(missing_ok=True)
        self.meta_path(image_id).unlink(missing_ok=True)
