"""High-resolution refinement: ordinary resize + SD 1.5 tiled image-to-image.

Three things are kept distinct in the output metadata:

* native generation resolution (what the generator produced),
* ordinary resizing (Lanczos, no new detail),
* generative refinement (SD 1.5 img2img over overlapping tiles adds detail).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from ..models.base import GenerateParams, ProgressSink
from ..models.stable_diffusion import StableDiffusion15


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return sorted(set(starts))


def _ramp(tile_w: int, tile_h: int, overlap: int) -> np.ndarray:
    def axis(n: int) -> np.ndarray:
        r = np.ones(n, np.float32)
        if overlap > 0 and n > 2 * overlap:
            edge = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
            r[:overlap] = edge
            r[-overlap:] = edge[::-1]
        return r

    return np.outer(axis(tile_h), axis(tile_w))[..., None]


def tiled_refine(
    sd: StableDiffusion15,
    image: Image.Image,
    params: GenerateParams,
    strength: float,
    progress: ProgressSink,
    tile: int = 512,
    overlap: int = 96,
) -> Image.Image:
    """Run SD 1.5 img2img over overlapping tiles and blend them with linear ramps."""
    w, h = image.size
    xs, ys = _tile_starts(w, tile, overlap), _tile_starts(h, tile, overlap)
    acc = np.zeros((h, w, 3), np.float32)
    wsum = np.zeros((h, w, 1), np.float32)
    total = len(xs) * len(ys)
    n = 0
    for y in ys:
        for x in xs:
            progress.check_cancelled()
            n += 1
            box = (x, y, min(w, x + tile), min(h, y + tile))
            crop = image.crop(box)
            progress.stage("refining", f"Generative refinement tile {n}/{total}", tile=n, tiles=total)
            p = replace(params, num_images=1, seed=params.seed + n, capture_attention=False)
            out = sd.img2img(crop, p, strength, progress).images[0]
            arr = np.asarray(out.convert("RGB").resize(crop.size), dtype=np.float32)
            wgt = _ramp(crop.width, crop.height, overlap)
            acc[box[1] : box[3], box[0] : box[2]] += arr * wgt
            wsum[box[1] : box[3], box[0] : box[2]] += wgt
    out_arr = np.clip(acc / np.maximum(wsum, 1e-6) + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out_arr)


def upscale_and_refine(
    sd: StableDiffusion15 | None,
    image: Image.Image,
    target_long_side: int,
    params: GenerateParams,
    progress: ProgressSink,
    strength: float = 0.28,
) -> tuple[Image.Image, dict[str, object]]:
    """Resize to ``target_long_side`` then (if SD 1.5 is available) refine generatively."""
    w, h = image.size
    s = target_long_side / max(w, h)
    meta: dict[str, object] = {"native_size": [w, h]}
    if s <= 1.0:
        meta.update(resized=False, refined=False, output_size=[w, h])
        return image, meta
    nw, nh = round(w * s / 8) * 8, round(h * s / 8) * 8
    progress.stage("refining", f"Resizing {w}x{h} -> {nw}x{nh} (Lanczos)")
    up = image.resize((nw, nh), Image.Resampling.LANCZOS)
    meta.update(resized=True, resize_method="lanczos", output_size=[nw, nh])
    if sd is None:
        meta.update(refined=False, note="SD 1.5 not installed: ordinary resize only")
        return up, meta
    refined = tiled_refine(sd, up, params, strength, progress)
    meta.update(refined=True, refine_model="sd15", refine_strength=strength)
    return refined, meta
