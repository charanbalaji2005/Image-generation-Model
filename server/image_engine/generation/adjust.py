"""Exact, non-generative pixel adjustments (OpenCV, uint8 LUTs)."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def apply_adjustments(img: Image.Image, adj: dict[str, float]) -> Image.Image:
    bgr = cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)
    if b := adj.get("brightness"):
        lut = np.clip(np.arange(256) + 255 * b, 0, 255).astype(np.uint8)
        bgr = cv2.LUT(bgr, lut)
    if c := adj.get("contrast"):
        f = 1 + c
        lut = np.clip((np.arange(256) - 128) * f + 128, 0, 255).astype(np.uint8)
        bgr = cv2.LUT(bgr, lut)
    if s := adj.get("saturation"):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lut = np.clip(np.arange(256) * (1 + s), 0, 255).astype(np.uint8)
        hsv[..., 1] = cv2.LUT(hsv[..., 1], lut)
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if t := adj.get("temperature"):
        b_ch, g_ch, r_ch = cv2.split(bgr)
        r_lut = np.clip(np.arange(256) * (1 + t), 0, 255).astype(np.uint8)
        b_lut = np.clip(np.arange(256) * (1 - t), 0, 255).astype(np.uint8)
        bgr = cv2.merge([cv2.LUT(b_ch, b_lut), g_ch, cv2.LUT(r_ch, r_lut)])
    if adj.get("grayscale"):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if sh := adj.get("sharpen"):
        blur = cv2.GaussianBlur(bgr, (0, 0), 1.2)
        bgr = cv2.addWeighted(bgr, 1 + sh, blur, -sh, 0)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
