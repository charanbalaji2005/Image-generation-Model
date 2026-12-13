"""Test fixtures.

The real checkpoints are multi-GB downloads, so integration tests build a *tiny,
randomly initialised* SD 1.5-architecture pipeline (same classes, same
4-channel UNet / CLIP / AutoencoderKL layout, much smaller) and install it into a
temporary ACIGE home exactly the way the downloader would. This exercises the real
loading, scheduling, masked-denoising, attention-capture, correction, API and job
code paths. It says nothing about image *quality*: outputs are noise.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

TINY_VOCAB_CHARS = None


def _byte_unicode() -> list[str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return [chr(c) for c in cs]


def _write_tokenizer(d: Path) -> int:
    chars = _byte_unicode()
    vocab: dict[str, int] = {}
    for c in chars:
        vocab[c] = len(vocab)
    for c in chars:
        vocab[c + "</w>"] = len(vocab)
    merges = []
    for word in ("cat", "dog", "red", "car", "the", "on", "a", "beach", "shirt", "mountain"):
        cur = [*list(word[:-1]), word[-1] + "</w>"]
        while len(cur) > 1:
            merges.append(f"{cur[0]} {cur[1]}")
            merged = cur[0] + cur[1]
            vocab.setdefault(merged, len(vocab))
            cur = [merged, *cur[2:]]
    vocab["<|startoftext|>"] = len(vocab)
    vocab["<|endoftext|>"] = len(vocab)
    d.mkdir(parents=True, exist_ok=True)
    (d / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (d / "merges.txt").write_text("#version: 0.2\n" + "\n".join(dict.fromkeys(merges)) + "\n", encoding="utf-8")
    return len(vocab)


def build_tiny_sd15(root: Path) -> None:
    from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

    torch.manual_seed(0)
    tok_dir = root / "_tok"
    vocab_size = _write_tokenizer(tok_dir)
    tokenizer = CLIPTokenizer(str(tok_dir / "vocab.json"), str(tok_dir / "merges.txt"), model_max_length=77)
    text_encoder = CLIPTextModel(
        CLIPTextConfig(
            hidden_size=32,
            intermediate_size=37,
            num_attention_heads=4,
            num_hidden_layers=2,
            vocab_size=vocab_size + 8,
            max_position_embeddings=77,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=1,
        )
    )
    unet = UNet2DConditionModel(
        sample_size=32,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 32, 64),
        down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=8,
        norm_num_groups=32,
    )
    vae = AutoencoderKL(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 32, 32, 32),
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        norm_num_groups=32,
        sample_size=64,
    )
    sched = DDIMScheduler(
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )
    pipe = StableDiffusionPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=sched,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    main = root / "models" / "sd15" / "main"
    pipe.save_pretrained(str(main), safe_serialization=True)
    files = []
    for p in sorted(main.rglob("*")):
        if p.is_file():
            files.append(
                {
                    "path": str(p.relative_to(main)).replace("\\", "/"),
                    "size": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                    "git_sha1": None,
                }
            )
    lock = {
        "key": "sd15",
        "complete": True,
        "repos": [
            {
                "role": "main",
                "repo_id": "test/tiny-sd15",
                "requested_revision": "main",
                "commit": "tiny",
                "use_variant": None,
                "license": "test",
                "gated": False,
                "total_bytes": sum(f["size"] for f in files),
                "files": files,
            }
        ],
    }
    (root / "models" / "sd15" / "acige.lock.json").write_text(json.dumps(lock), encoding="utf-8")


@pytest.fixture(scope="session")
def tiny_home(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("acige_home")
    build_tiny_sd15(root)
    return root


@pytest.fixture(scope="session")
def engine(tiny_home: Path):
    from image_engine.core.configuration import EngineSettings
    from image_engine.core.orchestrator import Engine

    settings = EngineSettings(home=tiny_home, device="cpu", quality_target=0.99, correction_time_budget_s=120)
    return Engine.create(settings)
