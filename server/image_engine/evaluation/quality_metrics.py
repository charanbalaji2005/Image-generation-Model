"""Deterministic image quality measurement (OpenCV/NumPy only, no learned models).

What these numbers are and are not:

* ``measurements`` are exact signal statistics (Laplacian variance, Immerkær noise
  sigma, luminance histogram, ...). They are reliable *as measurements*.
* ``technical_score`` maps them to 0..1 with hand-set, configurable curves.
  It detects blur, noise, poor exposure, low contrast and fragmented edges. It does
  **not** detect wrong anatomy, wrong object counts or other semantic errors.
* ``prompt_coverage`` (when SD 1.5 attention is available) is an *uncertain*
  estimate of whether each prompt word has a localised response in the image.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

ANALYSIS_SIZE = 512


def _to_bgr(img: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    return img


def _analysis(img: Image.Image | np.ndarray) -> np.ndarray:
    bgr = _to_bgr(img)
    h, w = bgr.shape[:2]
    s = ANALYSIS_SIZE / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return bgr


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkær (1996) fast noise variance estimation."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, k, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    return float(math.sqrt(math.pi / 2) * np.abs(conv).sum() / (6 * (w - 2) * (h - 2)))


def colorfulness(bgr: np.ndarray) -> float:
    """Hasler & Süsstrunk (2003) colourfulness metric."""
    b, g, r = (c.astype(np.float64) for c in cv2.split(bgr))
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def edge_continuity(gray: np.ndarray, min_len: int = 30) -> tuple[float, float]:
    """Return (edge density, fraction of edge pixels in components >= ``min_len``)."""
    edges = cv2.Canny(gray, 80, 160)
    total = int((edges > 0).sum())
    if total == 0:
        return 0.0, 0.0
    n, _labels, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
    long_px = int(stats[1:, cv2.CC_STAT_AREA][stats[1:, cv2.CC_STAT_AREA] >= min_len].sum()) if n > 1 else 0
    return total / edges.size, long_px / total


def entropy_bits(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(1.0, hist.sum())
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean SSIM of two grayscale uint8 images, optionally inside a boolean mask."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    saa = blur(a * a) - mu_a**2
    sbb = blur(b * b) - mu_b**2
    sab = blur(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (saa + sbb + c2))
    if mask is not None:
        if mask.sum() == 0:
            return 1.0
        return float(m[mask].mean())
    return float(m.mean())


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


@dataclass
class QualityReport:
    measurements: dict[str, float]
    subscores: dict[str, float]
    technical_score: float
    prompt_coverage: float | None = None
    weak_words: list[str] = field(default_factory=list)
    rank_score: float = 0.0
    flags: list[str] = field(default_factory=list)
    reliability: dict[str, str] = field(
        default_factory=lambda: {
            "measurements": "exact signal statistics",
            "technical_score": "heuristic weighting of measurements; blur/noise/exposure only",
            "prompt_coverage": "uncertain: SD 1.5 cross-attention probe, not object detection",
        }
    )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


WEIGHTS = {
    "sharpness": 0.25,
    "noise": 0.15,
    "exposure": 0.15,
    "contrast": 0.15,
    "edges": 0.15,
    "entropy": 0.10,
    "color": 0.05,
}


def measure(img: Image.Image | np.ndarray) -> QualityReport:
    bgr = _analysis(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lap = laplacian_variance(gray)
    sigma = noise_sigma(gray)
    mean_l = float(gray.mean())
    std_l = float(gray.std())
    clip_lo = float((gray <= 4).mean())
    clip_hi = float((gray >= 251).mean())
    sat = float(hsv[..., 1].mean() / 255.0)
    colorf = colorfulness(bgr)
    density, continuity = edge_continuity(gray)
    ent = entropy_bits(gray)
    meas = {
        "laplacian_variance": lap,
        "noise_sigma": sigma,
        "mean_luminance": mean_l,
        "rms_contrast": std_l / 255.0,
        "clipped_shadows": clip_lo,
        "clipped_highlights": clip_hi,
        "mean_saturation": sat,
        "colorfulness": colorf,
        "edge_density": density,
        "edge_continuity": continuity,
        "entropy_bits": ent,
    }
    c = std_l / 255.0
    sub = {
        "sharpness": _clip01((math.log10(lap + 1e-6) - 1.3) / 1.7),
        "noise": _clip01(1.0 - (sigma - 2.5) / 8.0),
        "exposure": _clip01(1.0 - 0.6 * abs(mean_l - 118) / 118 - 0.4 * min(1.0, 4 * (clip_lo + clip_hi))),
        "contrast": _clip01(c / 0.16) if c < 0.16 else (_clip01(1 - (c - 0.34) / 0.2) if c > 0.34 else 1.0),
        "edges": _clip01((continuity - 0.35) / 0.5) if density > 0.002 else 0.3,
        "entropy": _clip01((ent - 5.0) / 2.5),
        "color": 0.5 + 0.5 * _clip01(colorf / 40.0),
    }
    score = sum(WEIGHTS[k] * v for k, v in sub.items())
    flags = []
    if std_l < 3:
        flags.append("blank_image")
        score = 0.0
    if sub["sharpness"] < 0.3:
        flags.append("blurry")
    if sub["noise"] < 0.4:
        flags.append("noisy")
    if clip_lo + clip_hi > 0.15:
        flags.append("clipped_exposure")
    rep = QualityReport(measurements=meas, subscores=sub, technical_score=float(score), flags=flags)
    rep.rank_score = rep.technical_score
    return rep


def attach_prompt_coverage(rep: QualityReport, words: list[Any], weight: float = 0.25) -> QualityReport:
    """Fold an attention report (``generation.attention.WordAttention`` list) into the rank score."""
    if not words:
        return rep
    weak = [w.word for w in words if w.peak < 0.35 or w.coverage < 0.005]
    cov = 1.0 - len(weak) / len(words)
    rep.prompt_coverage = cov
    rep.weak_words = weak
    rep.rank_score = (1 - weight) * rep.technical_score + weight * cov
    return rep


@dataclass
class DefectMap:
    mask: np.ndarray  # uint8 0/255 at the original image size
    severity: float  # 0..1
    tiles_flagged: int
    tiles_total: int
    reasons: dict[str, int]


def localize_defects(img: Image.Image, grid: int = 8) -> DefectMap:
    """Flag tiles that are blurred-with-structure, unusually noisy or clipped.

    Smooth areas such as sky are not flagged: a tile counts as blurred only when
    it has coarse-scale structure (Sobel energy after a sigma-4 blur) but far less
    fine detail (Laplacian variance) than the image's typical structured tile.
    Intentional depth-of-field can be flagged too; the correction loop then only
    keeps a change if it measurably improves the score.
    """
    bgr = _analysis(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    th, tw = max(1, h // grid), max(1, w // grid)
    lap_v, sob_e, noise_v, clip_v = [], [], [], []
    for gy in range(grid):
        for gx in range(grid):
            t = gray[gy * th : (gy + 1) * th, gx * tw : (gx + 1) * tw]
            lap_v.append(laplacian_variance(t))
            coarse = cv2.GaussianBlur(t, (0, 0), 4)
            sx = cv2.Sobel(coarse, cv2.CV_64F, 1, 0)
            sy = cv2.Sobel(coarse, cv2.CV_64F, 0, 1)
            sob_e.append(float((sx * sx + sy * sy).mean()))
            noise_v.append(noise_sigma(t))
            clip_v.append(float(((t <= 4) | (t >= 251)).mean()))
    lap_a, sob_a, noi_a, clip_a = map(np.asarray, (lap_v, sob_e, noise_v, clip_v))
    ratio = lap_a / (sob_a + 1e-6)
    structured = sob_a > 20
    med_ratio = float(np.median(ratio[structured])) if structured.any() else 0.0
    med_noise = float(np.median(noi_a))
    blurred = structured & (ratio < 0.12 * med_ratio)
    noisy = noi_a > max(6.0, 2.5 * med_noise)
    clipped = clip_a > 0.6
    flagged = blurred | noisy | clipped
    oh, ow = _to_bgr(img).shape[:2]
    small = flagged.reshape(grid, grid).astype(np.uint8) * 255
    mask = cv2.resize(small, (ow, oh), interpolation=cv2.INTER_NEAREST)
    deficit = []
    for i in np.flatnonzero(flagged):
        d = 0.0
        if blurred[i]:
            d = max(d, 1 - ratio[i] / (0.12 * med_ratio + 1e-9))
        if noisy[i]:
            d = max(d, min(1.0, noi_a[i] / (3 * max(med_noise, 2.0)) - 0.5))
        if clipped[i]:
            d = max(d, clip_a[i])
        deficit.append(d)
    frac = float(flagged.mean())
    severity = _clip01(0.5 * frac * 4 + 0.5 * (float(np.mean(deficit)) if deficit else 0.0)) if deficit else 0.0
    return DefectMap(
        mask=mask,
        severity=severity,
        tiles_flagged=int(flagged.sum()),
        tiles_total=grid * grid,
        reasons={"blurred": int(blurred.sum()), "noisy": int(noisy.sum()), "clipped": int(clipped.sum())},
    )


def region_preservation(before: Image.Image, after: Image.Image, edit_mask: np.ndarray) -> float:
    """SSIM of the protected (unmasked) region between two same-size images."""
    a = cv2.cvtColor(np.asarray(before.convert("RGB")), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(np.asarray(after.convert("RGB").resize(before.size)), cv2.COLOR_RGB2GRAY)
    m = cv2.resize(edit_mask, before.size, interpolation=cv2.INTER_NEAREST) < 128
    return ssim(a, b, m)
