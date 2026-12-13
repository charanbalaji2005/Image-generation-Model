"""Two-phase (text encoder first, then denoiser) loading on a tiny random PixArt-Alpha pipeline.

Sana uses the same TwoPhaseTransformerModel code path with a Gemma encoder; it is
not exercised here because building a tiny Gemma tokenizer offline is impractical.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import sentencepiece as spm
import torch
from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, PixArtAlphaPipeline, PixArtTransformer2DModel
from transformers import T5Config, T5EncoderModel, T5Tokenizer

from image_engine.core.configuration import EngineSettings
from image_engine.core.orchestrator import Engine
from image_engine.models.base import GenerateParams, NullProgress


def build(root: Path) -> None:
    torch.manual_seed(0)
    tokd = root / "_spm"
    tokd.mkdir(parents=True, exist_ok=True)
    corpus = tokd / "c.txt"
    corpus.write_text(
        "\n".join(
            [
                "a red cat on the beach",
                "a dog in the park",
                "mountain landscape at dawn",
                "portrait of a person",
                "blue vase with flowers",
            ]
            * 40
        )
    )
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tokd / "spiece"),
        vocab_size=30,
        model_type="unigram",
        pad_id=0,
        eos_id=1,
        unk_id=2,
        bos_id=-1,
    )
    sp = spm.SentencePieceProcessor(model_file=str(tokd / "spiece.model"))
    tok = T5Tokenizer(
        vocab=[(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())],
        extra_ids=0,
        model_max_length=120,
    )
    te = T5EncoderModel(T5Config(vocab_size=max(64, len(tok)), d_model=32, d_ff=37, d_kv=8, num_heads=4, num_layers=2))
    tr = PixArtTransformer2DModel(
        sample_size=64,
        num_layers=2,
        patch_size=2,
        attention_head_dim=8,
        num_attention_heads=3,
        caption_channels=32,
        in_channels=4,
        cross_attention_dim=24,
        out_channels=8,
        attention_bias=True,
        activation_fn="gelu-approximate",
        num_embeds_ada_norm=1000,
        norm_type="ada_norm_single",
        norm_elementwise_affine=False,
        norm_eps=1e-6,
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
    )
    pipe = PixArtAlphaPipeline(
        tokenizer=tok, text_encoder=te, vae=vae, transformer=tr, scheduler=DPMSolverMultistepScheduler()
    )
    main = root / "models" / "pixart" / "main"
    pipe.save_pretrained(str(main), safe_serialization=True)
    files = [
        {
            "path": str(p.relative_to(main)),
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "git_sha1": None,
        }
        for p in sorted(main.rglob("*"))
        if p.is_file()
    ]
    (root / "models" / "pixart" / "acige.lock.json").write_text(
        json.dumps(
            {
                "key": "pixart",
                "complete": True,
                "repos": [{"role": "main", "repo_id": "t", "commit": "tiny", "use_variant": None, "files": files}],
            }
        )
    )


class Rec(NullProgress):
    def __init__(self) -> None:
        self.stages: list[tuple[str, str]] = []
        self.steps: list[tuple[int, int]] = []

    def stage(self, stage: str, message: str = "", **data: Any) -> None:
        self.stages.append((stage, message))

    def step(self, step: int, total: int, preview: Any = None) -> None:
        self.steps.append((step, total))


def test_pixart_two_phase_encode_cache_and_generate(tmp_path: Path) -> None:
    build(tmp_path)
    eng = Engine.create(EngineSettings(home=tmp_path, device="cpu"))
    m = eng.activate("pixart")
    assert m.pipe.text_encoder is None  # the denoiser is loaded without the 4.7B-parameter encoder
    r1 = Rec()
    out = m.txt2img(
        GenerateParams(prompt="a red cat", width=512, height=512, steps=3, guidance=4.5, seed=1, num_images=2), r1
    )
    assert [i.size for i in out.images] == [(512, 512), (512, 512)]
    assert r1.stages[0][0] == "encoding_prompt" and "Loading text encoder" in r1.stages[0][1]
    assert r1.steps[-1] == (3, 3)
    r2 = Rec()
    m.txt2img(
        GenerateParams(prompt="a red cat", width=512, height=512, steps=2, guidance=4.5, seed=1, scheduler="euler"), r2
    )
    assert r2.stages[0] == ("encoding_prompt", "Using cached text embeddings")
