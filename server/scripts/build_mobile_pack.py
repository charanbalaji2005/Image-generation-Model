"""Builds the on-device (mobile) model pack used by ACIGE Studio's "On this phone" engine.

The pack is Stable Diffusion 1.5 made small and fast enough for a phone CPU:

* LCM-LoRA (latent-consistency/lcm-lora-sdv1-5) is fused into the UNet, so 4 denoising
  steps replace 25-50 and classifier-free guidance is not needed (one UNet pass per step).
* The UNet and the CLIP text encoder are exported to ONNX and dynamically quantized to
  8-bit weights (about 4x smaller than fp32, and faster on ARM CPUs).
* The full SD VAE is replaced by TAESD (madebyollin/taesd), a ~2.5M parameter decoder /
  encoder that understands the same latent space.

Output (default: build/mobile_pack/):
    text_encoder.onnx   unet.onnx   taesd_decoder.onnx   taesd_encoder.onnx
    vocab.json   merges.txt   manifest.json

Usage (inside the server venv, needs: onnx onnxruntime onnxscript):
    python scripts/build_mobile_pack.py                       # build + int8 + self-test
    python scripts/build_mobile_pack.py --test-only --prompt "a red fox in snow" --seed 7

The reference generator at the bottom is the exact algorithm the Android engine runs
(packages/acige_ondevice), including its seeded noise generator, so the same seed gives the
same picture on the PC and on the phone.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

SD15_DIR = Path(os.environ.get("ACIGE_HOME", Path.home() / ".acige")) / "models" / "sd15" / "main"
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
TAESD = "madebyollin/taesd"
PACK_VERSION = 1
OPSET = 17


# --------------------------------------------------------------------------- export
def _export(module, args, path: Path, input_names, output_names, dynamic_axes):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            module,
            args,
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )


def _consolidate(src: Path, dst: Path) -> None:
    """Re-saves an exported model (which may be split into many external tensors) as one file
    or one file + one .data file."""
    import onnx

    model = onnx.load(str(src), load_external_data=True)
    size = sum(t.ByteSize() for t in model.graph.initializer)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if size > 1_900_000_000:
        onnx.save_model(model, str(dst), save_as_external_data=True, all_tensors_to_one_file=True,
                        location=dst.name + ".data", size_threshold=1024)
    else:
        onnx.save_model(model, str(dst))


def _quantize(src: Path, dst: Path, op_types: list[str]) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        op_types_to_quantize=op_types,
        weight_type=QuantType.QUInt8,  # ConvInteger on the ORT CPU provider takes uint8 weights
        per_channel=False,
        use_external_data_format=False,
        extra_options={"MatMulConstBOnly": True},
    )


def build(out: Path, work: Path, keep_fp32: bool) -> None:
    import torch
    from diffusers import AutoencoderTiny, StableDiffusionPipeline

    if not (SD15_DIR / "model_index.json").exists():
        sys.exit(f"SD 1.5 not found at {SD15_DIR}. Run: python -m image_engine models download sd15")
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    t0 = time.time()
    print("Loading SD 1.5 and fusing LCM-LoRA ...")
    pipe = StableDiffusionPipeline.from_pretrained(
        str(SD15_DIR), variant="fp16", torch_dtype=torch.float32, safety_checker=None,
        requires_safety_checker=False, local_files_only=True)
    pipe.load_lora_weights(LCM_LORA)
    pipe.fuse_lora(lora_scale=1.0)
    pipe.unload_lora_weights()
    unet = pipe.unet.eval().float()
    text_encoder = pipe.text_encoder.eval().float()

    # ---- text encoder: input_ids [1,77] int64 -> last_hidden_state [1,77,768]
    class TextEnc(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids):
            return self.m(input_ids=input_ids, return_dict=False)[0]

    print("Exporting text encoder ...")
    te_fp32 = work / "text_encoder" / "model.onnx"
    _export(TextEnc(text_encoder), (torch.zeros(1, 77, dtype=torch.int64),), te_fp32,
            ["input_ids"], ["last_hidden_state"], None)

    # ---- unet: sample [1,4,h,w], timestep [1] float, encoder_hidden_states [1,77,768] -> noise [1,4,h,w]
    class UNet(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, sample, timestep, encoder_hidden_states):
            return self.m(sample, timestep, encoder_hidden_states, return_dict=False)[0]

    print("Exporting UNet (fp32, a few minutes) ...")
    unet_raw = work / "unet_raw" / "model.onnx"
    _export(UNet(unet),
            (torch.randn(1, 4, 64, 64), torch.tensor([999.0]), torch.randn(1, 77, 768)),
            unet_raw, ["sample", "timestep", "encoder_hidden_states"], ["noise_pred"],
            {"sample": {2: "h", 3: "w"}, "noise_pred": {2: "h", 3: "w"}})
    unet_fp32 = work / "unet" / "model.onnx"
    _consolidate(unet_raw, unet_fp32)
    shutil.rmtree(unet_raw.parent, ignore_errors=True)
    del pipe, unet, text_encoder

    # ---- TAESD
    print("Exporting TAESD ...")
    taesd = AutoencoderTiny.from_pretrained(TAESD, torch_dtype=torch.float32).eval()

    class Dec(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, latents):  # SD latents (unscaled, as the UNet produces them) -> RGB in [0,1]
            return (self.m.decode(latents, return_dict=False)[0] / 2 + 0.5).clamp(0, 1)

    class Enc(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, image):  # RGB in [0,1] -> SD latents
            return self.m.encode(image * 2 - 1, return_dict=False)[0]

    _export(Dec(taesd), (torch.randn(1, 4, 64, 64),), out / "taesd_decoder.onnx", ["latents"], ["image"],
            {"latents": {2: "h", 3: "w"}, "image": {2: "H", 3: "W"}})
    _export(Enc(taesd), (torch.rand(1, 3, 512, 512),), out / "taesd_encoder.onnx", ["image"], ["latents"],
            {"image": {2: "H", 3: "W"}, "latents": {2: "h", 3: "w"}})

    # ---- int8
    print("Quantizing text encoder (int8) ...")
    _quantize(te_fp32, out / "text_encoder.onnx", ["MatMul", "Gemm"])
    print("Quantizing UNet (int8, a few minutes) ...")
    _quantize(unet_fp32, out / "unet.onnx", ["MatMul", "Gemm", "Conv"])

    for name in ("vocab.json", "merges.txt"):
        shutil.copy(SD15_DIR / "tokenizer" / name, out / name)
    manifest = {
        "name": "SD 1.5 LCM (mobile int8)",
        "version": PACK_VERSION,
        "base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "distillation": LCM_LORA,
        "vae": TAESD,
        "default_steps": 4,
        "default_size": 512,
        "files": {p.name: p.stat().st_size for p in sorted(out.iterdir()) if p.name != "manifest.json"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if not keep_fp32:
        for d in ("unet", "text_encoder"):
            shutil.rmtree(work / d, ignore_errors=True)
    print(f"Done in {time.time() - t0:.0f}s -> {out}")
    for k, v in manifest["files"].items():
        print(f"  {k:24s} {v / 1e6:8.1f} MB")


# ------------------------------------------------------------------ reference engine
MASK64 = (1 << 64) - 1


class SeededNoise:
    """SplitMix64 + Box-Muller. Mirrored exactly by SeededNoise.kt on Android."""

    def __init__(self, seed: int):
        self.state = seed & MASK64

    def _next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def _uniform(self) -> float:
        return (self._next() >> 11) * (1.0 / (1 << 53))

    def normal(self, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.float32)
        i = 0
        while i < n:
            u1 = 1.0 - self._uniform()
            u2 = self._uniform()
            r = math.sqrt(-2.0 * math.log(u1))
            out[i] = r * math.cos(2.0 * math.pi * u2)
            if i + 1 < n:
                out[i + 1] = r * math.sin(2.0 * math.pi * u2)
            i += 2
        return out


def alphas_cumprod() -> np.ndarray:
    betas = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=np.float64) ** 2
    return np.cumprod(1.0 - betas)


def lcm_timesteps(steps: int, strength: float = 1.0, original_steps: int = 50) -> list[int]:
    k = 1000 // original_steps
    origin = [(i + 1) * k - 1 for i in range(int(original_steps * strength))][::-1]
    idx = [int(math.floor(i * len(origin) / steps)) for i in range(steps)]
    return [origin[i] for i in idx]


def lcm_step(sample, eps, t, prev_t, ac, noise_fn):
    a_t = ac[t]
    a_prev = ac[prev_t] if prev_t >= 0 else ac[0]  # set_alpha_to_one=False -> final alpha = ac[0]
    scaled = t * 10.0
    c_skip = 0.25 / (scaled * scaled + 0.25)
    c_out = scaled / math.sqrt(scaled * scaled + 0.25)
    x0 = (sample - math.sqrt(1 - a_t) * eps) / math.sqrt(a_t)
    denoised = c_out * x0 + c_skip * sample
    if noise_fn is None:
        return denoised
    return (math.sqrt(a_prev) * denoised + math.sqrt(1 - a_prev) * noise_fn()).astype(np.float32)


class Reference:
    def __init__(self, pack: Path, threads: int = 0):
        import onnxruntime as ort
        from transformers import CLIPTokenizer

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        p = ["CPUExecutionProvider"]
        t0 = time.time()
        self.te = ort.InferenceSession(str(pack / "text_encoder.onnx"), so, providers=p)
        self.unet = ort.InferenceSession(str(pack / "unet.onnx"), so, providers=p)
        self.dec = ort.InferenceSession(str(pack / "taesd_decoder.onnx"), so, providers=p)
        self.load_s = time.time() - t0
        self.tok = CLIPTokenizer(str(pack / "vocab.json"), str(pack / "merges.txt"))
        self.ac = alphas_cumprod()

    def tokens(self, prompt: str) -> np.ndarray:
        ids = self.tok(prompt, padding="max_length", max_length=77, truncation=True).input_ids
        return np.array([ids], dtype=np.int64)

    def generate(self, prompt: str, seed: int, width=512, height=512, steps=4):
        timings = {}
        t0 = time.time()
        cond = self.te.run(None, {"input_ids": self.tokens(prompt)})[0]
        timings["text"] = time.time() - t0
        h, w = height // 8, width // 8
        rng = SeededNoise(seed)
        n = 4 * h * w
        latents = rng.normal(n).reshape(1, 4, h, w)
        ts = lcm_timesteps(steps)
        t1 = time.time()
        for i, t in enumerate(ts):
            eps = self.unet.run(None, {"sample": latents, "timestep": np.array([float(t)], np.float32),
                                       "encoder_hidden_states": cond})[0]
            last = i == len(ts) - 1
            prev = ts[i + 1] if not last else -1
            latents = lcm_step(latents, eps, t, prev, self.ac,
                               None if last else (lambda: rng.normal(n).reshape(1, 4, h, w)))
        timings["unet"] = time.time() - t1
        t2 = time.time()
        img = self.dec.run(None, {"latents": latents.astype(np.float32)})[0][0]
        timings["decode"] = time.time() - t2
        from PIL import Image

        arr = (np.transpose(img, (1, 2, 0)) * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr), timings


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=here / "build" / "mobile_pack")
    ap.add_argument("--work", type=Path, default=here / "build" / "mobile_work")
    ap.add_argument("--keep-fp32", action="store_true", help="keep the fp32 ONNX files in --work")
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--prompt", default="a cozy cabin in a snowy forest at sunset, highly detailed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    if not args.test_only:
        build(args.out, args.work, args.keep_fp32)

    ref = Reference(args.out, args.threads)
    img, tm = ref.generate(args.prompt, args.seed, args.size, args.size)
    dst = args.out.parent / f"mobile_test_seed{args.seed}.png"
    img.save(dst)
    print(f"Self-test: load {ref.load_s:.1f}s, text {tm['text']:.2f}s, unet {tm['unet']:.2f}s, "
          f"decode {tm['decode']:.2f}s -> {dst}")


if __name__ == "__main__":
    main()
