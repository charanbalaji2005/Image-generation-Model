"""Mask utilities: morphology, feathering, compositing, cropping, outpainting canvases.

Convention: masks are uint8 arrays (or L-mode images) where 255 = regenerate and
0 = protected.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


def to_mask_array(mask: Image.Image | np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    """Normalise any user mask (RGBA alpha, RGB, L) to a binary uint8 array."""
    if isinstance(mask, Image.Image):
        if mask.mode in ("RGBA", "LA"):
            arr = np.asarray(mask.getchannel("A"))
            if arr.max() == arr.min():  # fully opaque: fall back to luminance
                arr = np.asarray(mask.convert("L"))
        else:
            arr = np.asarray(mask.convert("L"))
    else:
        arr = mask
    if size is not None and (arr.shape[1], arr.shape[0]) != size:
        arr = cv2.resize(arr, size, interpolation=cv2.INTER_NEAREST)
    return np.where(arr >= 128, 255, 0).astype(np.uint8)


def _kernel(px: int) -> np.ndarray:
    px = max(1, int(px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))


def dilate(mask: np.ndarray, px: int) -> np.ndarray:
    return mask if px <= 0 else cv2.dilate(mask, _kernel(px))


def erode(mask: np.ndarray, px: int) -> np.ndarray:
    return mask if px <= 0 else cv2.erode(mask, _kernel(px))


def feather(mask: np.ndarray, px: int) -> np.ndarray:
    """Soft alpha in 0..1 (float32)."""
    alpha = mask.astype(np.float32) / 255.0
    if px <= 0:
        return alpha
    k = 2 * int(px) + 1
    return cv2.GaussianBlur(alpha, (k, k), px / 2.0)


def composite(base: Image.Image, patch: Image.Image, mask: np.ndarray, feather_px: int) -> Image.Image:
    """Blend ``patch`` over ``base`` inside ``mask``; pixels outside the feather stay bit-identical."""
    b = np.asarray(base.convert("RGB")).astype(np.float32)
    p = np.asarray(patch.convert("RGB").resize(base.size, Image.Resampling.LANCZOS)).astype(np.float32)
    m = (
        mask
        if (mask.shape[1], mask.shape[0]) == base.size
        else cv2.resize(mask, base.size, interpolation=cv2.INTER_NEAREST)
    )
    a = feather(m, feather_px)[..., None]
    out = p * a + b * (1.0 - a)
    out_u8 = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    keep = a[..., 0] <= 0.0
    out_u8[keep] = np.asarray(base.convert("RGB"))[keep]
    return Image.fromarray(out_u8)


@dataclass
class Crop:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def size(self) -> tuple[int, int]:
        return self.x1 - self.x0, self.y1 - self.y0


def mask_bbox(mask: np.ndarray, pad_frac: float = 0.25, min_side: int = 128) -> Crop | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    h, w = mask.shape
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    pad = int(max(bw, bh) * pad_frac)
    side = max(min_side, bw + 2 * pad, bh + 2 * pad)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sw, sh = min(w, side), min(h, side)
    nx0 = int(np.clip(cx - sw // 2, 0, w - sw))
    ny0 = int(np.clip(cy - sh // 2, 0, h - sh))
    return Crop(nx0, ny0, nx0 + sw, ny0 + sh)


def crop_work_size(crop_size: tuple[int, int], target: int = 512, multiple: int = 8) -> tuple[int, int]:
    """Size to process a crop at: long side ``target`` (upscaling small regions adds detail)."""
    w, h = crop_size
    s = target / max(w, h)
    return max(multiple, round(w * s / multiple) * multiple), max(multiple, round(h * s / multiple) * multiple)


def background_mask(img: Image.Image, iterations: int = 5) -> np.ndarray:
    """Deterministic foreground/background split with GrabCut seeded by a centred rectangle.

    Returns 255 for background. Works best for a single centred subject; the result is
    an approximation and the app lets the user refine it with the brush.
    """
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    s = 512 / max(h, w)
    small = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else bgr
    sh, sw = small.shape[:2]
    rect = (int(sw * 0.12), int(sh * 0.08), int(sw * 0.76), int(sh * 0.88))
    gc_mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(small, gc_mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:  # keep the largest foreground component
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg = np.where(labels == largest, 255, 0).astype(np.uint8)
    closed = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, _kernel(5))
    bg = np.asarray(255 - closed, dtype=np.uint8)
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_NEAREST)


def mask_from_heatmap(heat: np.ndarray, threshold: float = 0.45, grow_px: int = 12) -> np.ndarray:
    m = np.where(heat >= threshold, 255, 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        keep = np.zeros_like(m)
        areas = stats[1:, cv2.CC_STAT_AREA]
        for i in np.flatnonzero(areas >= max(16, 0.15 * areas.max())):
            keep[labels == i + 1] = 255
        m = keep
    return dilate(m, grow_px)


def outpaint_canvas(img: Image.Image, left: int, right: int, top: int, bottom: int) -> tuple[Image.Image, np.ndarray]:
    """Extend the canvas with edge-reflected pixels (a neutral init) and return the new-area mask."""
    arr = np.asarray(img.convert("RGB"))
    ext = cv2.copyMakeBorder(arr, top, bottom, left, right, cv2.BORDER_REFLECT_101)
    # Blur the reflected strip heavily so the model is not anchored to mirrored content.
    blurred = cv2.GaussianBlur(ext, (0, 0), 25)
    h, w = ext.shape[:2]
    mask = np.full((h, w), 255, np.uint8)
    mask[top : top + arr.shape[0], left : left + arr.shape[1]] = 0
    init = np.where(mask[..., None] > 0, blurred, ext)
    return Image.fromarray(init), mask


def opencv_fill(img: Image.Image, mask: np.ndarray) -> Image.Image:
    """Classical Telea inpainting, used as the initial fill before diffusion for object removal."""
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    filled = cv2.inpaint(bgr, mask, 9, cv2.INPAINT_TELEA)
    return Image.fromarray(cv2.cvtColor(filled, cv2.COLOR_BGR2RGB))
