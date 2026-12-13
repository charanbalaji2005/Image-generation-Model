"""Deterministic adaptive model router.

Scores = configurable architectural priors blended with this machine's measured
history (quality score, latency, user favourites). With no history the priors
decide; after ~10 runs in a category the measurements dominate. Every decision
carries human-readable reasons so the app can show "why this model".
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .model_registry import MODEL_KEYS, MODEL_SPECS, ModelKey

CATEGORY_WORDS: dict[str, tuple[str, ...]] = {
    "portrait": ("portrait", "face", "headshot", "woman", "man", "person", "girl", "boy", "selfie", "people"),
    "product": ("product", "packshot", "bottle", "studio shot", "watch", "sneaker", "perfume", "cosmetic"),
    "landscape": ("landscape", "mountain", "valley", "forest", "ocean", "beach", "desert", "lake", "sunset"),
    "architecture": ("building", "interior", "architecture", "house", "skyscraper", "room", "cathedral"),
    "anime": ("anime", "manga", "cel shaded", "chibi"),
    "illustration": (
        "illustration",
        "cartoon",
        "vector",
        "flat design",
        "watercolor",
        "painting",
        "concept art",
        "oil painting",
        "sketch",
        "character design",
    ),
    "typography": ("poster", "logo", "text", "typography", "sign", "lettering", "title", "saying", "words"),
}
SPATIAL = (
    "left of",
    "right of",
    "behind",
    "in front of",
    "on top of",
    "under",
    "above",
    "below",
    "next to",
    "beside",
    "between",
    "inside",
    "on the left",
    "on the right",
)
NUMBERS = ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "pair of", "several", "many")
PHOTO_WORDS = ("photo", "photograph", "photorealistic", "realistic", "dslr", "35mm", "85mm", "cinematic", "raw")

# Initial priors (0..1). These describe architecture traits documented by the model authors
# (resolution, text encoder capacity, speed); they are replaced by measurements over time.
PRIORS: dict[str, dict[str, float]] = {
    "sd15": {"speed": 1.0, "composition": 0.35, "highres": 0.2, "photo": 0.6, "art": 0.6, "text": 0.1},
    "sana": {"speed": 0.7, "composition": 0.7, "highres": 1.0, "photo": 0.7, "art": 0.65, "text": 0.35},
    "pixart": {"speed": 0.5, "composition": 0.8, "highres": 0.7, "photo": 0.65, "art": 0.75, "text": 0.3},
    "wurstchen": {"speed": 0.8, "composition": 0.55, "highres": 0.75, "photo": 0.55, "art": 0.7, "text": 0.2},
}


@dataclass
class PromptAnalysis:
    words: int
    objects: int
    counts: int
    spatial: int
    category: str
    photographic: bool
    wants_text: bool
    complexity: float


def analyze_prompt(prompt: str) -> PromptAnalysis:
    p = prompt.lower()
    words = len(re.findall(r"[a-z0-9']+", p))
    objects = 1 + p.count(" and ") + p.count(",") // 2 + p.count(" with ")
    counts = sum(len(re.findall(rf"\b{re.escape(n)}\b", p)) for n in NUMBERS) + len(re.findall(r"\b\d+\b", p))
    spatial = sum(p.count(s) for s in SPATIAL)
    cat_scores = {c: sum(1 for w in ws if re.search(rf"\b{re.escape(w)}\b", p)) for c, ws in CATEGORY_WORDS.items()}
    category = max(cat_scores, key=lambda c: cat_scores[c]) if max(cat_scores.values()) > 0 else "general"
    wants_text = bool(re.search(r"[\"“][^\"”]+[\"”]", prompt)) or cat_scores["typography"] > 0
    photographic = any(w in p for w in PHOTO_WORDS) or category in ("portrait", "product", "landscape")
    complexity = min(1.0, 0.12 * (objects - 1) + 0.2 * spatial + 0.15 * counts + words / 70)
    return PromptAnalysis(words, objects, counts, spatial, category, photographic, wants_text, round(complexity, 3))


@dataclass
class RouteCandidate:
    model: ModelKey
    score: float
    prior: float
    measured: float | None
    samples: int
    reasons: list[str] = field(default_factory=list)


@dataclass
class RoutingDecision:
    analysis: PromptAnalysis
    ranked: list[RouteCandidate]
    excluded: dict[str, str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "analysis": asdict(self.analysis),
            "ranked": [asdict(c) for c in self.ranked],
            "excluded": self.excluded,
        }


class RouterStats:
    """Per-model, per-category running means persisted to JSON."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.data: dict[str, dict[str, dict[str, float]]] = {}
        if path.exists():
            try:
                self.data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.data = {}

    def get(self, model: str, category: str) -> dict[str, float]:
        return self.data.get(model, {}).get(category, {"n": 0, "score": 0.0, "latency": 0.0, "fav": 0})

    def record(self, model: str, category: str, score: float, latency_s: float) -> None:
        with self._lock:
            s = self.data.setdefault(model, {}).setdefault(category, {"n": 0, "score": 0.0, "latency": 0.0, "fav": 0})
            n = s["n"] + 1
            s["score"] += (score - s["score"]) / n
            s["latency"] += (latency_s - s["latency"]) / n
            s["n"] = n
            self._save()

    def favourite(self, model: str, category: str, delta: int) -> None:
        with self._lock:
            s = self.data.setdefault(model, {}).setdefault(category, {"n": 0, "score": 0.0, "latency": 0.0, "fav": 0})
            s["fav"] = max(0, s.get("fav", 0) + delta)
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        tmp.replace(self.path)


class ModelRouter:
    def __init__(self, stats: RouterStats, priors: dict[str, dict[str, float]] | None = None) -> None:
        self.stats = stats
        self.priors = priors or PRIORS

    def route(
        self,
        prompt: str,
        *,
        installed: set[str],
        target_long_side: int,
        mode: str,
        device: str,
        free_ram_gb: float,
        exclude: set[str] | None = None,
        forced: str | None = None,
    ) -> RoutingDecision:
        a = analyze_prompt(prompt)
        excluded: dict[str, str] = {}
        ranked: list[RouteCandidate] = []
        for key in MODEL_KEYS:
            if key not in installed:
                excluded[key] = "not installed"
                continue
            if exclude and key in exclude:
                excluded[key] = "excluded for this attempt"
                continue
            if forced and key != forced:
                excluded[key] = "user selected another model"
                continue
            # PixArt's T5-XXL encoder needs ~10 GB of system RAM when it runs on the CPU.
            if key == "pixart" and free_ram_gb < 10.5 and not forced:
                excluded[key] = f"needs ~10 GB free RAM for its T5 encoder ({free_ram_gb:.1f} GB free)"
                continue
            pr = self.priors[key]
            reasons: list[str] = []
            w_speed = 0.55 if mode == "fast" else (0.25 if a.complexity < 0.3 else 0.1)
            w_comp = 0.15 + 0.5 * a.complexity
            w_hires = 0.4 if target_long_side >= 1024 else 0.05
            w_style = 0.25
            w_text = 0.25 if a.wants_text else 0.0
            style = pr["photo"] if a.photographic else pr["art"]
            prior = (
                w_speed * pr["speed"]
                + w_comp * pr["composition"]
                + w_hires * pr["highres"]
                + w_style * style
                + w_text * pr["text"]
            ) / (w_speed + w_comp + w_hires + w_style + w_text)
            if w_speed >= 0.25 and pr["speed"] >= 0.9:
                reasons.append("fastest model; prompt is simple or Fast mode")
            if a.complexity >= 0.4 and pr["composition"] >= 0.7:
                reasons.append(f"prompt complexity {a.complexity:.2f}: strong text encoder for composition")
            if target_long_side >= 1024 and pr["highres"] >= 0.7:
                reasons.append(f"native {MODEL_SPECS[key].native_resolution}px suits {target_long_side}px output")
            st = self.stats.get(key, a.category)
            n = int(st.get("n", 0))
            measured = None
            score = prior
            if n > 0:
                # Measured quality minus a latency penalty, plus a small favourite bonus.
                lat_pen = min(0.2, st["latency"] / 600) if mode in ("fast", "balanced") else 0.0
                measured = st["score"] - lat_pen + min(0.1, 0.02 * st.get("fav", 0))
                wgt = n / (n + 10)
                score = (1 - wgt) * prior + wgt * measured
                reasons.append(f"{n} past runs in '{a.category}': mean quality {st['score']:.2f}")
            if device == "cpu" and key != "sd15":
                score -= 0.1
                reasons.append("CPU-only device: penalised for latency")
            ranked.append(
                RouteCandidate(
                    key, round(score, 4), round(prior, 4), None if measured is None else round(measured, 4), n, reasons
                )
            )
        ranked.sort(key=lambda c: c.score, reverse=True)
        return RoutingDecision(a, ranked, excluded)
