"""Deterministic parsing of natural-language edit instructions (no language model).

Each instruction is matched against explicit patterns and turned into an
``EditPlan`` naming the operation, the conditioning prompt, the strength and where
its mask comes from. Anything that does not match is reported as unsupported
with examples of phrasings that are, instead of being guessed at.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Op = Literal[
    "cutout",
    "background",
    "remove",
    "replace",
    "insert",
    "recolor",
    "restyle",
    "relight",
    "convert",
    "refine",
    "auto_correct",
    "outpaint",
    "upscale",
    "adjust",
    "unsupported",
]
MaskSource = Literal["user", "attention", "background", "outpaint", "none"]

COLORS = (
    "red", "orange", "yellow", "green", "blue", "purple", "violet", "pink", "black", "white", "gray", "grey",
    "brown", "beige", "gold", "golden", "silver", "navy", "teal", "turquoise", "maroon", "cream", "olive",
)  # fmt: skip
GLOBAL_STYLES = {
    "cinematic": "cinematic film still, dramatic composition, anamorphic lighting, film grain",
    "dramatic": "dramatic lighting, high contrast, moody atmosphere",
    "moody": "moody atmosphere, muted tones, soft shadows",
    "vibrant": "vibrant colors, vivid, saturated",
    "realistic": "photorealistic, natural lighting, detailed textures",
    "photorealistic": "photorealistic, natural lighting, detailed textures",
    "vintage": "vintage photograph, faded film colors, grain",
    "dreamy": "dreamy soft focus, pastel tones, glow",
}
DETERMINISTIC_ADJUST = {
    "brighter": {"brightness": 0.15},
    "darker": {"brightness": -0.15},
    "black and white": {"grayscale": 1.0},
    "grayscale": {"grayscale": 1.0},
    "warmer": {"temperature": 0.15},
    "cooler": {"temperature": -0.15},
    "sharper": {"sharpen": 0.6},
    "more contrast": {"contrast": 0.2},
    "more saturated": {"saturation": 0.25},
    "less saturated": {"saturation": -0.25},
}
VAGUE_TARGETS = {
    "", "image", "photo", "picture", "it", "this", "details", "detail", "quality", "everything", "object",
    "selection", "selected", "region", "area", "part", "selected area", "selected region", "thing",
}  # fmt: skip

EXAMPLES = [
    "Change the background to a beach",
    "Remove the background",
    "Make the shirt black",
    "Replace the cup with a vase of flowers",
    "Add a mountain behind the subject",
    "Remove the selected object",
    "Make the image cinematic",
    "Change the lighting to sunset",
    "Convert the image into a watercolor illustration",
    "Improve the selected facial region",
    "Extend the image horizontally",
    "Make it brighter / warmer / black and white",
    "Upscale to 2x",
]


@dataclass
class EditPlan:
    op: Op
    prompt: str = ""
    target: str = ""
    strength: float = 0.6
    mask_source: MaskSource = "none"
    needs_mask: bool = False
    outpaint: dict[str, float] = field(default_factory=dict)
    adjust: dict[str, float] = field(default_factory=dict)
    upscale: float = 1.0
    model_hint: str = "sd15"
    message: str = ""

    @property
    def supported(self) -> bool:
        return self.op != "unsupported"

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["supported"] = self.supported
        return d


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().strip(".!").strip())
    return re.sub(r"^(the|a|an|this|that|my|selected|the selected)\s+", "", s, flags=re.I).strip()


def _ctx(context: str, extra: str) -> str:
    return ", ".join(x for x in (extra.strip(), context.strip()) if x)


def parse_instruction(text: str, *, has_mask: bool, context_prompt: str = "") -> EditPlan:
    t = re.sub(r"\s+", " ", text.strip().lower()).rstrip(".!")

    def mask_or(target):
        return "user" if has_mask else ("attention" if _clean(target) not in VAGUE_TARGETS else "none")

    # Deterministic, exact adjustments first ("make it brighter").
    for phrase, adj in DETERMINISTIC_ADJUST.items():
        if (
            re.fullmatch(
                rf"(make|turn|set) (the image|the photo|it|this|everything)?\s*(a bit |slightly |much )?"
                rf"(more )?{re.escape(phrase)}",
                t,
            )
            or t == phrase
        ):
            return EditPlan(op="adjust", adjust=adj, message=f"Exact pixel adjustment: {phrase}")

    if re.fullmatch(r"(?:remove|delete|erase|cut out|clear|drop) (?:the )?background|cut ?out(?: the subject)?", t):
        return EditPlan(
            op="cutout",
            target="background",
            mask_source="user" if has_mask else "background",
            message="Deterministic cut-out (GrabCut or your brushed area); background becomes transparent",
        )

    if m := re.fullmatch(r"(?:change|replace|make|set|swap|turn) (?:the )?background (?:to|into|with|as|for) (.+)", t):
        x = _clean(m.group(1))
        return EditPlan(
            op="background",
            target="background",
            prompt=_ctx(context_prompt, x),
            strength=1.0,
            mask_source="user" if has_mask else "background",
            message="Background found with GrabCut (centre subject assumed); refine with the brush if needed",
        )

    if m := re.fullmatch(r"replace (?:the )?(.+?) with (.+)", t):
        target, x = _clean(m.group(1)), _clean(m.group(2))
        src = mask_or(target)
        return EditPlan(
            op="replace",
            target=target,
            prompt=_ctx(context_prompt, x),
            strength=0.9,
            mask_source=src,
            needs_mask=src == "none",
        )

    if m := re.fullmatch(r"(?:remove|delete|erase|get rid of|take out) ?(?:the )?(.*)", t):
        target = _clean(m.group(1))
        src = mask_or(target)
        return EditPlan(
            op="remove",
            target=target,
            strength=0.65,
            mask_source=src,
            needs_mask=src == "none",
            prompt=_ctx(context_prompt, "empty scene, seamless natural continuation of the surroundings"),
            message="Classical fill, then SD 1.5 masked denoising",
        )

    color_re = "|".join(COLORS)
    if m := re.fullmatch(
        rf"(?:make|turn|change|color|colour|paint|recolor|recolour) (?:the )?(.+?) "
        rf"(?:to |into |in |be )?((?:dark |light |bright |pale )?(?:{color_re}))",
        t,
    ):
        target, color = _clean(m.group(1)), m.group(2)
        if target not in VAGUE_TARGETS:
            src = mask_or(target)
            return EditPlan(
                op="recolor",
                target=target,
                prompt=_ctx(context_prompt, f"{color} {target}"),
                strength=0.75,
                mask_source=src,
                needs_mask=src == "none",
            )

    if m := re.fullmatch(
        r"(?:add|insert|put|place|include) (?:a |an |the |some )?(.+?)"
        r"(?: (behind|next to|beside|in front of|on|above|below|to the left of|to the right of|near) (.+))?",
        t,
    ):
        obj, rel, where = _clean(m.group(1)), m.group(2), m.group(3) or ""
        if has_mask:
            return EditPlan(
                op="insert", target=obj, prompt=_ctx(context_prompt, obj), strength=0.95, mask_source="user"
            )
        if rel == "behind" and re.search(r"subject|person|man|woman|me|him|her|them|model", where):
            return EditPlan(
                op="insert",
                target=obj,
                prompt=_ctx(context_prompt, f"{obj} in the background"),
                strength=0.9,
                mask_source="background",
                message="Placed in the detected background region",
            )
        return EditPlan(
            op="insert",
            target=obj,
            prompt=_ctx(context_prompt, obj),
            strength=0.95,
            needs_mask=True,
            message="Brush the area where it should appear, then apply again",
        )

    if m := re.fullmatch(r"(?:change|set|make|turn) (?:the )?light(?:ing)? (?:to|into|like) (.+)", t):
        x = _clean(m.group(1))
        return EditPlan(
            op="relight",
            prompt=_ctx(context_prompt, f"{x} lighting"),
            strength=0.45,
            mask_source="user" if has_mask else "none",
        )

    if m := re.fullmatch(r"(?:make|turn) (?:the image|the photo|it|this|everything) (?:look )?(?:more )?(.+)", t):
        s = m.group(1).strip()
        if s in GLOBAL_STYLES:
            return EditPlan(
                op="restyle",
                prompt=_ctx(context_prompt, GLOBAL_STYLES[s]),
                strength=0.4,
                mask_source="user" if has_mask else "none",
            )

    if m := re.fullmatch(
        r"(?:convert|turn|transform|render|redraw|make) (?:the image |the photo |it |this |the picture )?"
        r"(?:in)?to (?:an? |the )?(.+?)(?: style)?",
        t,
    ):
        x = _clean(m.group(1))
        return EditPlan(
            op="convert",
            prompt=_ctx(context_prompt, f"{x} style"),
            strength=0.6,
            mask_source="user" if has_mask else "none",
            message="Strong image-to-image: composition is kept, identity may drift",
        )

    if m := re.fullmatch(r"(?:improve|enhance|fix|refine|repair|clean up|correct) ?(?:the )?(?:selected )?(.*)", t):
        target = _clean(m.group(1))
        target = re.sub(r"\b(region|area|part)\b", "", target).strip()
        if has_mask:
            return EditPlan(
                op="refine",
                target=target,
                prompt=_ctx(context_prompt, f"highly detailed {target}".strip()),
                strength=0.35,
                mask_source="user",
            )
        if target and target not in VAGUE_TARGETS:
            return EditPlan(
                op="refine",
                target=target,
                prompt=_ctx(context_prompt, f"highly detailed {target}"),
                strength=0.35,
                mask_source="attention",
            )
        return EditPlan(op="auto_correct", prompt=context_prompt, message="Automatic quality correction loop")

    if m := re.fullmatch(
        r"(?:extend|expand|outpaint|widen|enlarge the canvas)(?: the image| the photo| it| the canvas)?"
        r"(?: (horizontally|vertically|to the left|to the right|left|right|up|down|upwards|downwards|"
        r"on the left|on the right|at the top|at the bottom|everywhere|in all directions))?"
        r"(?: by (\d+) ?%)?",
        t,
    ):
        d = (m.group(1) or "horizontally").replace("to the ", "").replace("on the ", "").replace("at the ", "")
        amt = min(1.0, int(m.group(2)) / 100) if m.group(2) else 0.25
        sides = {
            "horizontally": {"left": amt, "right": amt},
            "vertically": {"top": amt, "bottom": amt},
            "left": {"left": amt},
            "right": {"right": amt},
            "up": {"top": amt},
            "upwards": {"top": amt},
            "top": {"top": amt},
            "down": {"bottom": amt},
            "downwards": {"bottom": amt},
            "bottom": {"bottom": amt},
            "everywhere": {"left": amt, "right": amt, "top": amt, "bottom": amt},
            "in all directions": {"left": amt, "right": amt, "top": amt, "bottom": amt},
        }[d]
        return EditPlan(op="outpaint", outpaint=sides, prompt=context_prompt, strength=1.0, mask_source="outpaint")

    if m := re.fullmatch(
        r"(?:upscale|enlarge|increase (?:the )?resolution)(?: (?:it|the image))?(?: (?:to |by )?(\d)x)?"
        r"|make it (\d)x|make it (?:higher|high) resolution",
        t,
    ):
        f = float(next((g for g in m.groups() if g), "2"))
        return EditPlan(
            op="upscale",
            upscale=min(4.0, max(1.5, f)),
            prompt=context_prompt,
            strength=0.28,
            message="Lanczos resize + SD 1.5 tiled generative refinement",
        )

    return EditPlan(
        op="unsupported",
        message="This instruction can't be mapped reliably to an operation the four models support. Try: "
        + "; ".join(EXAMPLES[:6]),
    )
