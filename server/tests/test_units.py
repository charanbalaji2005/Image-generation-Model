"""Fast unit tests: metrics, masks, instruction parsing, routing, registry, adapters."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from image_engine.core.adapters import AdapterRegistry, classify
from image_engine.core.exceptions import AdapterIncompatibleError, DownloadError
from image_engine.core.model_registry import select_files
from image_engine.core.model_router import ModelRouter, RouterStats, analyze_prompt
from image_engine.correction import masks as M
from image_engine.evaluation.quality_metrics import localize_defects, measure, noise_sigma, ssim
from image_engine.generation.adjust import apply_adjustments
from image_engine.generation.instructions import parse_instruction


def textured(seed: int = 0, size: int = 512) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    for _ in range(60):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p1 = tuple(int(x) for x in rng.integers(0, size, 2))
        p2 = tuple(int(x) for x in rng.integers(0, size, 2))
        cv2.rectangle(img, p1, p2, c, -1 if rng.random() < 0.5 else 3)
        cv2.circle(img, p1, int(rng.integers(5, 60)), c, 2)
    return Image.fromarray(img)


# ---------------------------------------------------------------- metrics
def test_sharp_beats_blurred_and_blank_scores_zero() -> None:
    sharp = textured()
    blurred = sharp.filter(__import__("PIL.ImageFilter", fromlist=["GaussianBlur"]).GaussianBlur(6))
    assert measure(sharp).technical_score > measure(blurred).technical_score
    assert "blurry" in measure(blurred).flags
    blank = Image.new("RGB", (256, 256), (0, 0, 0))
    rep = measure(blank)
    assert rep.technical_score == 0.0 and "blank_image" in rep.flags


def test_noise_sigma_tracks_added_noise() -> None:
    base = np.full((256, 256), 128, np.uint8)
    rng = np.random.default_rng(1)
    noisy = np.clip(base + rng.normal(0, 10, base.shape), 0, 255).astype(np.uint8)
    assert noise_sigma(base) < 0.5
    assert 7 < noise_sigma(noisy) < 13


def test_localize_defects_flags_blurred_patch_not_flat_sky() -> None:
    img = np.array(textured(3))
    img[:128, :] = (180, 200, 230)  # flat "sky" must not be flagged
    patch = img[256:384, 256:384]
    img[256:384, 256:384] = cv2.GaussianBlur(patch, (0, 0), 7)
    dm = localize_defects(Image.fromarray(img))
    assert dm.tiles_flagged >= 1
    assert dm.mask[300, 300] == 255
    assert dm.mask[40, 40] == 0


def test_ssim_identity() -> None:
    g = np.array(textured().convert("L"))
    assert ssim(g, g) == pytest.approx(1.0)


# ---------------------------------------------------------------- masks
def test_composite_leaves_protected_pixels_identical() -> None:
    base, patch = textured(1), textured(2)
    mask = np.zeros((512, 512), np.uint8)
    mask[200:300, 200:300] = 255
    out = np.array(M.composite(base, patch, mask, feather_px=10))
    b = np.array(base)
    far = np.ones((512, 512), bool)
    far[170:330, 170:330] = False
    assert np.array_equal(out[far], b[far])
    assert not np.array_equal(out[240:260, 240:260], b[240:260, 240:260])


def test_mask_from_rgba_alpha_and_bbox() -> None:
    rgba = Image.new("RGBA", (100, 80), (0, 0, 0, 0))
    rgba.paste((255, 255, 255, 255), (10, 10, 30, 30))
    m = M.to_mask_array(rgba)
    assert m.shape == (80, 100) and m[15, 15] == 255 and m[50, 50] == 0
    crop = M.mask_bbox(m, min_side=32)
    assert crop is not None and crop.x0 <= 10 and crop.x1 >= 30


def test_outpaint_canvas() -> None:
    canvas, mask = M.outpaint_canvas(textured(), 64, 64, 0, 0)
    assert canvas.size == (640, 512)
    assert mask[:, :64].min() == 255 and mask[:, 64:576].max() == 0


def test_adjustments_exact() -> None:
    img = Image.new("RGB", (8, 8), (100, 100, 100))
    assert np.array(apply_adjustments(img, {"brightness": 0.1}))[0, 0, 0] == 125
    gray = apply_adjustments(Image.new("RGB", (4, 4), (255, 0, 0)), {"grayscale": 1})
    px = np.array(gray)[0, 0]
    assert px[0] == px[1] == px[2]


# ---------------------------------------------------------------- instructions
@pytest.mark.parametrize(
    ("text", "has_mask", "op", "source"),
    [
        ("Change the background to a beach", False, "background", "background"),
        ("Make the shirt black", False, "recolor", "attention"),
        ("Make the shirt black", True, "recolor", "user"),
        ("Add a mountain behind the subject", False, "insert", "background"),
        ("Remove the selected object", True, "remove", "user"),
        ("Make the image cinematic", False, "restyle", "none"),
        ("Change the lighting to sunset", False, "relight", "none"),
        ("Convert the image into an illustration", False, "convert", "none"),
        ("Improve the selected facial region", True, "refine", "user"),
        ("Extend the image horizontally", False, "outpaint", "outpaint"),
        ("make it brighter", False, "adjust", "none"),
        ("Replace the cup with a vase of flowers", False, "replace", "attention"),
        ("upscale 2x", False, "upscale", "none"),
        ("Remove the background", False, "cutout", "background"),
        ("remove the background", True, "cutout", "user"),
    ],
)
def test_instruction_parsing(text: str, has_mask: bool, op: str, source: str) -> None:
    plan = parse_instruction(text, has_mask=has_mask, context_prompt="a photo of a man")
    assert plan.op == op
    assert plan.mask_source == source
    assert not plan.needs_mask


def test_instruction_needs_mask_and_unsupported() -> None:
    assert parse_instruction("Remove the selected object", has_mask=False).needs_mask
    assert parse_instruction("Add a hat", has_mask=False).needs_mask
    plan = parse_instruction("write me a poem about cats", has_mask=False)
    assert not plan.supported and "Try:" in plan.message


def test_outpaint_amounts() -> None:
    plan = parse_instruction("extend the image to the left by 40%", has_mask=False)
    assert plan.outpaint == {"left": 0.4}


# ---------------------------------------------------------------- router
def test_prompt_analysis() -> None:
    a = analyze_prompt("a cat")
    b = analyze_prompt("two red apples to the left of a blue vase, a cat behind the table and a lamp next to a book")
    assert a.complexity < 0.2 < b.complexity
    assert b.spatial >= 3 and b.counts >= 1
    assert analyze_prompt("professional portrait of a woman").category == "portrait"
    assert analyze_prompt('a poster that says "OPEN"').wants_text


def test_router_prefers_fast_for_simple_and_composition_for_complex(tmp_path: Path) -> None:
    r = ModelRouter(RouterStats(tmp_path / "s.json"))
    all4 = {"sd15", "sana", "pixart", "wurstchen"}
    simple = r.route("a cat", installed=all4, target_long_side=512, mode="fast", device="cuda", free_ram_gb=12)
    assert simple.ranked[0].model == "sd15"
    complex_ = r.route(
        "three red apples to the left of a blue vase on top of a wooden table, a cat behind it, "
        "and two candles next to a book",
        installed=all4,
        target_long_side=1024,
        mode="quality",
        device="cuda",
        free_ram_gb=12,
    )
    assert complex_.ranked[0].model in ("pixart", "sana")
    low_ram = r.route("a cat", installed=all4, target_long_side=512, mode="balanced", device="cuda", free_ram_gb=6)
    assert "pixart" in low_ram.excluded


def test_router_history_overrides_priors(tmp_path: Path) -> None:
    stats = RouterStats(tmp_path / "s.json")
    for _ in range(40):
        stats.record("wurstchen", "general", 0.95, 5.0)
        stats.record("sd15", "general", 0.2, 5.0)
    r = ModelRouter(stats)
    d = r.route(
        "a cat", installed={"sd15", "wurstchen"}, target_long_side=512, mode="quality", device="cuda", free_ram_gb=12
    )
    assert d.ranked[0].model == "wurstchen"
    assert RouterStats(tmp_path / "s.json").get("sd15", "general")["n"] == 40  # persisted


# ---------------------------------------------------------------- registry
def test_select_files_variant_and_skips() -> None:
    files = [
        ("model_index.json", 1),
        ("v1-5-pruned.ckpt", 7),
        ("v1-5-pruned-emaonly.safetensors", 4),
        ("unet/config.json", 1),
        ("unet/diffusion_pytorch_model.safetensors", 3),
        ("unet/diffusion_pytorch_model.fp16.safetensors", 2),
        ("unet/diffusion_pytorch_model.bin", 3),
        ("vae/diffusion_pytorch_model.fp16.safetensors", 1),
        ("vae/diffusion_pytorch_model.safetensors", 1),
        ("tokenizer/vocab.json", 1),
    ]
    names, variant = select_files(files, "fp16")
    assert variant == "fp16"
    assert "unet/diffusion_pytorch_model.fp16.safetensors" in names
    assert not any(n.endswith((".ckpt", ".bin")) or n.startswith("v1-5") for n in names)
    names2, variant2 = select_files([*files, ("text_encoder/model.safetensors", 5)], "fp16")
    assert variant2 is None and "unet/diffusion_pytorch_model.safetensors" in names2
    with pytest.raises(DownloadError):
        select_files([("unet/diffusion_pytorch_model.bin", 3)], None)


# ---------------------------------------------------------------- adapters
def _fake_safetensors(path: Path, tensors: dict[str, list[int]]) -> None:
    header = {k: {"dtype": "F16", "shape": s, "data_offsets": [0, 0]} for k, s in tensors.items()}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def test_adapter_classification(tmp_path: Path) -> None:
    k = "lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn2_to_k.lora_down.weight"
    assert classify({k: {"shape": [16, 768]}})[0] == "sd15"
    with pytest.raises(AdapterIncompatibleError):
        classify({k: {"shape": [16, 2048]}})
    with pytest.raises(AdapterIncompatibleError):
        classify({"lora_te2_text_model.lora_down.weight": {"shape": [4, 1280]}})
    src = tmp_path / "up.safetensors"
    _fake_safetensors(src, {k: [8, 768]})
    reg = AdapterRegistry(tmp_path / "adapters")
    info = reg.add("Film Look v1", src)
    assert info.architecture == "sd15" and info.rank == 8
    assert reg.get("Film Look v1")[1].exists()
    assert [a.name for a in reg.list()] == ["Film Look v1"]
