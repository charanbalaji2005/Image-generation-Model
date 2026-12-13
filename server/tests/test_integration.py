"""Integration tests on a tiny random SD 1.5-architecture pipeline (CPU).

These verify that real Diffusers pipelines are driven correctly end-to-end:
loading from an installed model folder, schedulers, cancellation, attention
capture, masked denoising with protected-region preservation, correction with
rollback, edits, outpainting and tiled refinement. Image quality is not tested.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from PIL import Image

from image_engine.core.configuration import GenerationMode
from image_engine.core.exceptions import GenerationCancelledError, InvalidRequestError
from image_engine.core.schemas import CorrectRequest, EditRequest, GenerationRequest
from image_engine.correction.masked_denoising import regional_regenerate
from image_engine.correction.refinement import tiled_refine
from image_engine.models.base import GenerateParams, NullProgress


class Recorder(NullProgress):
    def __init__(self, cancel_after: int | None = None) -> None:
        self.stages: list[str] = []
        self.steps: list[tuple[int, int]] = []
        self.cancel_after = cancel_after

    def stage(self, stage: str, message: str = "", **data: Any) -> None:
        self.stages.append(stage)

    def step(self, step: int, total: int, preview: Image.Image | None = None) -> None:
        self.steps.append((step, total))

    def check_cancelled(self) -> None:
        if self.cancel_after is not None and len(self.steps) >= self.cancel_after:
            raise GenerationCancelledError()


def test_model_store_verify_detects_corruption(engine) -> None:
    assert engine.store.verify("sd15") == []
    lock = engine.store.read_lock("sd15")
    target = engine.store.repo_dir("sd15", "main") / lock["repos"][0]["files"][-1]["path"]
    original = target.read_bytes()
    try:
        target.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        assert any("mismatch" in p for p in engine.store.verify("sd15"))
    finally:
        target.write_bytes(original)
    assert engine.store.verify("sd15") == []


@pytest.mark.parametrize("scheduler", ["dpmpp_2m_karras", "euler", "euler_a", "ddim", "unipc"])
def test_sd15_txt2img_schedulers_and_real_progress(engine, scheduler: str) -> None:
    sd = engine.activate("sd15")
    rec = Recorder()
    out = sd.txt2img(
        GenerateParams(prompt="a red cat", width=256, height=256, steps=3, seed=7, scheduler=scheduler), rec
    )
    assert out.images[0].size == (256, 256)
    assert rec.steps[-1] == (3, 3)


def test_sd15_is_seed_deterministic(engine) -> None:
    sd = engine.activate("sd15")
    p = GenerateParams(prompt="a dog", width=256, height=256, steps=2, seed=11)
    a = np.array(sd.txt2img(p, NullProgress()).images[0])
    b = np.array(sd.txt2img(p, NullProgress()).images[0])
    assert np.array_equal(a, b)


def test_cancellation_stops_denoising(engine) -> None:
    sd = engine.activate("sd15")
    rec = Recorder(cancel_after=2)
    with pytest.raises(GenerationCancelledError):
        sd.txt2img(GenerateParams(prompt="a cat", width=256, height=256, steps=10), rec)
    assert len(rec.steps) == 2


def test_attention_capture_and_probe(engine) -> None:
    sd = engine.activate("sd15")
    out = sd.txt2img(
        GenerateParams(prompt="a red car on the beach", width=256, height=256, steps=2, capture_attention=True),
        NullProgress(),
    )
    maps = out.attention[0]
    words = [w for w, _ in maps.words]
    assert words[:3] == ["a", "red", "car"]
    heat = maps.word_map("car", (256, 256))
    assert heat is not None and heat.shape == (256, 256) and heat.min() >= 0 and heat.max() <= 1
    probed = sd.probe(out.images[0], "a red car")
    assert probed is not None and probed.maps.shape[2] == 77


def test_regional_regeneration_preserves_protected_pixels(engine) -> None:
    sd = engine.activate("sd15")
    base = sd.txt2img(GenerateParams(prompt="a cat", width=256, height=256, steps=2, seed=1), NullProgress()).images[0]
    mask = np.zeros((256, 256), np.uint8)
    mask[96:160, 96:160] = 255
    out = regional_regenerate(
        sd, base, mask, GenerateParams(prompt="a dog", steps=4, seed=2), 0.8, NullProgress(), feather_px=8, grow_px=4
    )
    a, b = np.array(base), np.array(out)
    far = np.ones((256, 256), bool)
    far[70:186, 70:186] = False
    assert np.array_equal(a[far], b[far]), "pixels outside the mask must be bit-identical"
    assert not np.array_equal(a[110:150, 110:150], b[110:150, 110:150])


def test_tiled_refine_covers_large_image(engine) -> None:
    sd = engine.activate("sd15")
    img = Image.new("RGB", (640, 512), (120, 90, 60))
    rec = Recorder()
    out = tiled_refine(sd, img, GenerateParams(prompt="texture", steps=4), 0.5, rec, tile=512, overlap=96)
    assert out.size == (640, 512)
    assert rec.stages.count("refining") == 2


def test_engine_generate_quality_mode_with_correction(engine) -> None:
    rec = Recorder()
    req = GenerationRequest(
        prompt="a red cat on a beach",
        mode=GenerationMode.QUALITY,
        steps=2,
        seed=5,
        num_images=1,
        correction_iterations=2,
    )
    res = engine.generate(req, rec)
    assert res["routing"]["ranked"][0]["model"] == "sd15"
    img = res["images"][0]
    assert engine.images.path(img["id"]).exists()
    assert img["quality"]["prompt_coverage"] is not None  # SD 1.5 attention probe ran
    corr = res["correction"]
    assert corr is not None and 1 <= len(corr["steps"]) <= 2
    assert corr["stop_reason"] in {"max_iterations_reached", "no_meaningful_improvement", "no_applicable_strategy"}
    # rollback: the final score is never below the starting score
    assert corr["final_score"] >= corr["steps"][0]["score_before"] - 1e-9
    for stage in ("routing", "evaluating", "saving"):
        assert stage in rec.stages


def test_engine_generate_research_mode_keeps_intermediates(engine) -> None:
    req = GenerationRequest(prompt="a dog", mode=GenerationMode.RESEARCH, steps=2, seed=9, correction_iterations=0)
    res = engine.generate(req, NullProgress())
    assert len(res["intermediates"]) == 3  # 4 candidates, 1 returned
    assert res["resources"]["peak_ram_gb"] > 0


def test_reference_guided_generation(engine) -> None:
    ref_id = engine.images.import_image(Image.new("RGB", (300, 200), (200, 30, 30)))
    req = GenerationRequest(
        prompt="a red dog",
        steps=4,
        seed=1,
        reference_image_id=ref_id,
        reference_strength=0.7,
        correction_iterations=0,
        aspect_ratio="3:2",
    )
    res = engine.generate(req, NullProgress())
    assert any("reference image" in n for n in res["notes"])


def test_hires_output_is_labelled(engine) -> None:
    req = GenerationRequest(
        prompt="a cat", mode=GenerationMode.ULTRA, steps=2, seed=3, output_long_side=768, correction_iterations=0
    )
    res = engine.generate(req, NullProgress())
    meta = res["images"][0]["resolution"]
    assert meta["resized"] is True and meta["refined"] is True and meta["output_size"][0] == 768


def _source(engine) -> str:
    img = Image.new("RGB", (256, 256), (40, 120, 200))
    arr = np.array(img)
    arr[80:200, 90:170] = (230, 200, 160)  # a centred "subject"
    return engine.images.import_image(Image.fromarray(arr), {"prompt": "portrait of a person"})


@pytest.mark.parametrize(
    "instruction",
    [
        "make it brighter",
        "Make the image cinematic",
        "Change the lighting to sunset",
        "Convert the image into a watercolor illustration",
        "Change the background to a beach",
    ],
)
def test_edit_instructions_without_mask(engine, instruction: str) -> None:
    res = engine.edit(
        EditRequest(image_id=_source(engine), instruction=instruction, steps=3, seed=1), None, NullProgress()
    )
    out = res["images"][0]
    assert engine.images.path(out["id"]).exists()
    assert (out["width"], out["height"]) == (256, 256)


def test_cutout_produces_transparent_background(engine) -> None:
    res = engine.edit(EditRequest(image_id=_source(engine), instruction="Remove the background"), None, NullProgress())
    out = Image.open(engine.images.path(res["images"][0]["id"]))
    assert out.mode == "RGBA"
    alpha = np.array(out.getchannel("A"))
    assert alpha[5, 5] == 0 and alpha[140, 130] == 255  # corner is background, centre is the subject


def test_edit_with_user_mask_and_outpaint(engine) -> None:
    sid = _source(engine)
    mask = Image.new("L", (256, 256), 0)
    mask.paste(255, (100, 100, 150, 150))
    res = engine.edit(
        EditRequest(image_id=sid, instruction="Remove the selected object", steps=3), mask, NullProgress()
    )
    assert res["images"][0]["protected_region_ssim"] > 0.99
    res2 = engine.edit(EditRequest(image_id=sid, region_prompt="a golden lamp", steps=3), mask, NullProgress())
    assert res2["plan"]["op"] == "replace"
    res3 = engine.edit(
        EditRequest(image_id=sid, instruction="Extend the image horizontally", steps=3), None, NullProgress()
    )
    assert res3["images"][0]["width"] == 256 + 2 * 64


def test_edit_errors_are_explicit(engine) -> None:
    sid = _source(engine)
    with pytest.raises(InvalidRequestError):
        engine.edit(EditRequest(image_id=sid, instruction="Add a hat"), None, NullProgress())
    from image_engine.core.exceptions import UnsupportedOperationError

    with pytest.raises(UnsupportedOperationError):
        engine.edit(EditRequest(image_id=sid, instruction="write a poem"), None, NullProgress())


def test_correct_with_user_mask_never_regresses(engine) -> None:
    sid = _source(engine)
    mask = Image.new("L", (256, 256), 0)
    mask.paste(255, (60, 60, 120, 120))
    res = engine.correct(CorrectRequest(image_id=sid, prompt="a person", iterations=2), mask, NullProgress())
    c = res["correction"]
    assert c["final_score"] >= c["steps"][0]["score_before"] - 1e-9
    for s in c["steps"]:
        assert s["strategy"] == "masked_user"
