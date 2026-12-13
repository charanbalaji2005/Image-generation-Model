"""Regional regeneration with SD 1.5 masked denoising + protected-region compositing."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PIL import Image

from ..models.base import GenerateParams, ProgressSink
from ..models.stable_diffusion import StableDiffusion15
from . import masks as M


def regional_regenerate(
    sd: StableDiffusion15,
    image: Image.Image,
    mask: np.ndarray,
    params: GenerateParams,
    strength: float,
    progress: ProgressSink,
    *,
    init: Image.Image | None = None,
    feather_px: int = 12,
    grow_px: int = 6,
    crop_threshold: float = 0.45,
    work_long_side: int = 512,
) -> Image.Image:
    """Regenerate ``mask`` (255 = regenerate) inside ``image`` and return the composited result.

    Small regions are cropped (with context) and processed at SD 1.5's native
    resolution, which gives them more pixels than they have in the full image.
    ``init`` optionally supplies different starting pixels for the masked area
    (e.g. a classical fill for object removal); unmasked pixels always come from
    ``image``.
    """
    m = M.to_mask_array(mask, image.size)
    if m.max() == 0:
        return image.copy()
    work_mask = M.dilate(m, grow_px)
    source = image if init is None else M.composite(image, init, work_mask, 0)
    area = float((work_mask > 0).mean())
    crop = M.mask_bbox(work_mask) if area < crop_threshold else None
    if crop is None:
        crop = M.Crop(0, 0, image.width, image.height)
    region = source.crop((crop.x0, crop.y0, crop.x1, crop.y1))
    region_mask = work_mask[crop.y0 : crop.y1, crop.x0 : crop.x1]
    ws = M.crop_work_size(crop.size, target=work_long_side, multiple=8)
    region_in = region.resize(ws, Image.Resampling.LANCZOS)
    mask_in = Image.fromarray(region_mask).resize(ws, Image.Resampling.NEAREST)
    p = replace(params, num_images=1, width=ws[0], height=ws[1], capture_attention=False)
    out = sd.masked(region_in, mask_in, p, strength, progress)
    patch = out.images[0].resize(crop.size, Image.Resampling.LANCZOS)
    full_patch = source.copy()
    full_patch.paste(patch, (crop.x0, crop.y0))
    # Composite against the *original* image so protected pixels are untouched.
    return M.composite(image, full_patch, work_mask, feather_px)
