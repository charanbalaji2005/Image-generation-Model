"""Cross-attention capture for Stable Diffusion 1.5.

Two uses:

* During SD 1.5 generation, average cond-branch cross-attention at the 1/4 latent
  resolution layers to get a per-token heat map.
* ``probe_attention`` runs SD 1.5's UNet once or a few times on a *noised copy of
  any image* (from any of the four models) to localise prompt words. This is the
  approach used by DAAM-style attribution. It is an approximation: a weak or
  diffuse map is a hint that an object may be missing or small, never proof.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

STOPWORDS = {
    "a", "an", "the", "of", "and", "in", "on", "with", "at", "to", "for", "by", "from", "is", "are",
    "very", "highly", "detailed", "photo", "image", "picture", "style", "quality", "best", "high",
    "8k", "4k", "hd", "realistic", "photorealistic", "cinematic", "lighting", ",", ".", "!", "background",
}  # fmt: skip


class AttentionStore:
    def __init__(self, target_tokens: int, cfg: bool) -> None:
        self.target_tokens = target_tokens
        self.cfg = cfg
        self.sum: torch.Tensor | None = None
        self.count = 0
        self.active = True

    def add(self, probs: torch.Tensor) -> None:
        self.sum = probs if self.sum is None else self.sum + probs
        self.count += 1


class _StoreProcessor:
    def __init__(self, store: AttentionStore, inner: Any) -> None:
        self.store = store
        self.inner = inner

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        st = self.store
        if (
            st.active
            and encoder_hidden_states is not None
            and hidden_states.ndim == 3
            and hidden_states.shape[1] == st.target_tokens
        ):
            with torch.no_grad():
                ehs = encoder_hidden_states
                if getattr(attn, "norm_cross", None):
                    ehs = attn.norm_encoder_hidden_states(ehs)
                q = attn.head_to_batch_dim(attn.to_q(hidden_states))
                k = attn.head_to_batch_dim(attn.to_k(ehs))
                probs = attn.get_attention_scores(q, k, None)
                b = hidden_states.shape[0]
                probs = probs.reshape(b, attn.heads, probs.shape[1], probs.shape[2]).mean(1)
                if st.cfg and b % 2 == 0:
                    probs = probs[b // 2 :]
                st.add(probs.float().cpu())
        return self.inner(
            attn,
            hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            temb=temb,
            **kwargs,
        )


@contextlib.contextmanager
def capture(unet: Any, latent_h: int, latent_w: int, cfg: bool) -> Iterator[AttentionStore]:
    """Temporarily wrap every cross-attention processor of ``unet``."""
    store = AttentionStore(target_tokens=(latent_h // 4) * (latent_w // 4), cfg=cfg)
    original = dict(unet.attn_processors)
    wrapped = {
        name: (_StoreProcessor(store, proc) if name.endswith("attn2.processor") else proc)
        for name, proc in original.items()
    }
    unet.set_attn_processor(wrapped)
    try:
        yield store
    finally:
        unet.set_attn_processor(original)


@dataclass
class WordAttention:
    word: str
    peak: float  # max of the normalised map relative to the strongest word (0..1)
    coverage: float  # fraction of the image above half the map's own maximum
    strength: float  # mean attention mass relative to the strongest word


class AttentionMaps:
    """Per-word attention maps for one image (batch index already selected)."""

    def __init__(self, maps: np.ndarray, words: list[tuple[str, list[int]]]) -> None:
        self.maps = maps  # (h, w, T) float32
        self.words = words

    @classmethod
    def from_store(
        cls, store: AttentionStore, tokenizer: Any, prompt: str, latent_h: int, latent_w: int, index: int = 0
    ) -> AttentionMaps | None:
        if store.sum is None or store.count == 0:
            return None
        avg = (store.sum / store.count)[min(index, store.sum.shape[0] - 1)]  # (HW, T)
        h, w = latent_h // 4, latent_w // 4
        maps = avg.reshape(h, w, -1).numpy().astype(np.float32)
        return cls(maps, words_to_tokens(tokenizer, prompt))

    def word_map(self, word: str, size: tuple[int, int]) -> np.ndarray | None:
        """Return the map for ``word`` resized to ``size`` (w, h), normalised to 0..1."""
        word = word.lower().strip()
        idx: list[int] = []
        for w, toks in self.words:
            if w == word or (len(word) > 3 and word in w):
                idx.extend(toks)
        if not idx:
            parts = [p for p in re.split(r"\W+", word) if p and p not in STOPWORDS]
            for p in parts:
                for w, toks in self.words:
                    if w == p:
                        idx.extend(toks)
        idx = [i for i in idx if i < self.maps.shape[2]]
        if not idx:
            return None
        m = self.maps[:, :, idx].mean(axis=2)
        m = m - m.min()
        if m.max() > 0:
            m = m / m.max()
        return cv2.resize(m, size, interpolation=cv2.INTER_CUBIC).clip(0, 1)

    def report(self) -> list[WordAttention]:
        content = [(w, t) for w, t in self.words if w not in STOPWORDS and len(w) > 1]
        if not content:
            return []
        stats = []
        for w, toks in content:
            toks = [i for i in toks if i < self.maps.shape[2]]
            if not toks:
                continue
            m = self.maps[:, :, toks].mean(axis=2)
            mx = float(m.max())
            cov = float((m > 0.5 * mx).mean()) if mx > 0 else 0.0
            stats.append((w, mx, cov, float(m.mean())))
        if not stats:
            return []
        top_peak = max(s[1] for s in stats) or 1.0
        top_mean = max(s[3] for s in stats) or 1.0
        return [WordAttention(w, p / top_peak, c, m / top_mean) for w, p, c, m in stats]


def words_to_tokens(tokenizer: Any, prompt: str) -> list[tuple[str, list[int]]]:
    """Group CLIP BPE tokens into words. Token index 0 is BOS, so indices start at 1."""
    ids = tokenizer(prompt, truncation=True, max_length=tokenizer.model_max_length).input_ids
    toks = tokenizer.convert_ids_to_tokens(ids)
    words: list[tuple[str, list[int]]] = []
    cur, cur_idx = "", []
    for i, t in enumerate(toks[1:-1], start=1):
        end = t.endswith("</w>")
        cur += t.replace("</w>", "")
        cur_idx.append(i)
        if end:
            words.append((cur.lower(), cur_idx))
            cur, cur_idx = "", []
    if cur:
        words.append((cur.lower(), cur_idx))
    return words


@torch.no_grad()
def probe_attention(
    pipe: Any, image: Image.Image, prompt: str, timesteps: tuple[int, ...] = (300, 500, 700), seed: int = 0
) -> AttentionMaps | None:
    """Localise prompt words in an existing image using SD 1.5's UNet cross-attention."""
    from diffusers import DDPMScheduler

    device = pipe._execution_device
    dtype = pipe.unet.dtype
    w, h = image.size
    w8, h8 = max(64, (w // 32) * 32), max(64, (h // 32) * 32)
    img = image.convert("RGB").resize((w8, h8), Image.Resampling.LANCZOS)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0)
    x = x.to(device=device, dtype=pipe.vae.dtype)
    latents = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
    latents = latents.to(dtype)
    embeds, _ = pipe.encode_prompt(prompt, device, 1, False)
    noiser = DDPMScheduler.from_config(pipe.scheduler.config)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lh, lw = latents.shape[-2:]
    with capture(pipe.unet, lh, lw, cfg=False) as store:
        for t in timesteps:
            noise = torch.randn(latents.shape, generator=gen).to(device=device, dtype=dtype)
            tt = torch.tensor([t], device=device)
            noisy = noiser.add_noise(latents, noise, tt)
            pipe.unet(noisy, tt, encoder_hidden_states=embeds.to(dtype)).sample  # noqa: B018
    return AttentionMaps.from_store(store, pipe.tokenizer, prompt, lh, lw)
