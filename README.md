# ACIGE Studio

A Flutter image creation and editing app, plus the local GPU server it talks to. The server runs
**ACIGE** (Adaptive Collaborative Image Generation Engine), which combines exactly four open
architectures:

| Model | Role in ACIGE | Diffusers pipeline |
|---|---|---|
| Stable Diffusion 1.5 | Fast generation, img2img, **all masked/regional correction**, attention analysis, tiled hi-res refinement | `StableDiffusionPipeline` (+ img2img / inpaint `from_pipe`) |
| Sana 0.6B | High-resolution alternative generator (1024 px native) | `SanaPipeline` |
| PixArt-Alpha | Composition-heavy alternative generator (T5-XXL text encoder) | `PixArtAlphaPipeline` |
| Würstchen v2 | Fast compressed-latent alternative generator | `WuerstchenPriorPipeline` + `WuerstchenDecoderPipeline` |

No external APIs, no extra pretrained models and no language model are used. Everything runs on
your own hardware.

```
 Flutter app (Android / Windows / Linux / macOS)
   Create · Edit · Gallery · Settings      (images stored locally on the device)
        │  HTTP + WebSocket on your LAN, paired with a 6-digit code
        ▼
 ACIGE server  (python -m image_engine serve)
   prompt ─► router ─► generate candidates (one model on the GPU at a time)
          ─► measure quality ─► rank ─► correction loop with rollback ─► hi-res refine ─► save
```

## Folder layout

```
server/            Python engine + FastAPI server + tests
  image_engine/
    core/          configuration, model registry/downloader, memory manager, router, orchestrator
    models/        sd15, sana, pixart, wurstchen adapters (+ shared two-phase loader)
    generation/    schedulers, SD 1.5 attention capture/probe, instruction parser, exact adjustments
    correction/    masks, masked denoising, refinement (tiled), closed-loop correction engine
    evaluation/    deterministic quality metrics, candidate ranking
    api/           FastAPI app, pairing/auth, single-GPU job queue with progress events
  tests/           62 tests (unit, integration on tiny pipelines, HTTP/WebSocket)
  scripts/         install_linux.sh (Linux/WSL2), install_windows.ps1
app/               Flutter app (lib/, test/, tool/)
```

## Quick start

### 1. Server (on the PC with the GPU)

```bash
cd server
./scripts/install_linux.sh            # Windows: .\scripts\install_windows.ps1
source .venv/bin/activate
python -m image_engine doctor         # GPU, VRAM, RAM, disk, installed models
python -m image_engine models plan sd15
python -m image_engine models download sd15     # then sana / wurstchen / pixart as needed
python -m image_engine serve          # prints http://<LAN-IP>:8765 and a pairing code
```

The command line works without the app too:

```bash
python -m image_engine generate --prompt "A cinematic mountain landscape" --mode quality
python -m image_engine generate --model sana --prompt "A realistic portrait" --aspect 3:4
python -m image_engine edit --image photo.png --instruction "Change the background to a beach"
python -m image_engine correct --image output.png --mask mask.png
python -m image_engine models verify
```

Gated repositories need `HF_TOKEN` set in the environment. After installation everything runs
offline (`local_files_only=True`).

### 2. App

Requires Flutter 3.41 or newer (tested against the 3.50 API surface).

```bash
cd app
./tool/setup.sh        # Windows: .\tool\setup.ps1
flutter run
flutter build apk --release
```

`setup` generates the platform folders with `flutter create`, then `tool/patch_platforms.dart`
adds the Android INTERNET permission, cleartext HTTP for the LAN server and the macOS network
entitlement. Then it runs `flutter analyze` and `flutter test`.

In the app go to **Settings**, enter the server address and the pairing code.

**WSL2:** a server inside WSL2 is not reachable from your phone by default. Either enable mirrored
networking (`[wsl2] networkingMode=mirrored` in `%UserProfile%\.wslconfig`) or run the server on
Windows directly. Allow TCP 8765 in Windows Firewall for private networks.

## What the engine does

**Routing.** The prompt is analysed deterministically (object count, spatial relations, numbers,
category, photo vs art, text). Each installed model gets a score from configurable architectural
priors (speed, composition, high-res, style). Those priors are blended with *measured* history on
your machine (quality score, latency, your favourites), stored in `~/.acige/state/router_stats.json`.
After about 10 runs in a category the measurements dominate. Every decision is returned with its
reasons.

**Modes.**

| Mode | What it does |
|---|---|
| Fast | 1 model, 0.6× steps, no correction |
| Balanced | 1 model, 1 correction pass |
| Quality | 3 candidates from the top 2 models, up to 3 correction passes, attention-based prompt coverage |
| Ultra | Quality + SD 1.5 tiled generative refinement |
| Research (API/CLI) | 4 candidates from up to 4 models, all intermediates kept |

**Memory.** Only one model is resident at a time. Sana's Gemma-2 2B and PixArt's T5-XXL encoders
are loaded *separately* (on the CPU when VRAM < 12 GB), the prompt is encoded, embeddings are
cached on disk and the encoder is freed. Only then does the small denoiser run on the GPU. Out of
memory errors retry once at 75 % resolution. PixArt is skipped automatically when less than about
10.5 GB of RAM is free, because its T5 encoder needs that much on the CPU.

**Quality measurement.** Only deterministic OpenCV/NumPy measurements are used: Laplacian
sharpness, Immerkær noise σ, exposure and clipping, RMS contrast, Hasler–Süsstrunk colourfulness,
edge continuity, entropy, and SSIM for protected regions. *Prompt coverage* comes from an SD 1.5
cross-attention probe on the finished image (DAAM-style) and is labelled **uncertain**. The engine
does **not** claim to detect wrong anatomy, wrong counts or missing objects reliably.

**Correction loop.** It picks one strategy per pass:
- masked SD 1.5 regeneration of blurred/noisy/clipped tiles, or of your brushed mask;
- generating an alternative with another model;
- low-strength global SD 1.5 refinement.

It then re-scores the result. It accepts only an improvement above `min_improvement` that also
keeps protected pixels (SSIM ≥ 0.97), and otherwise rolls back. It stops when the target is
reached, after 2 consecutive failures, after 3 iterations by default, when the time budget runs
out, or on OOM or cancel.

**Masked editing without an inpainting checkpoint.** `StableDiffusionInpaintPipeline.from_pipe`
on the standard 4-channel SD 1.5 UNet runs latent-blend masked denoising. Small regions are
cropped with context and processed at 512 px. The result is composited back so that pixels outside
the feathered mask stay **bit-identical** (this is tested).

**Edit instructions** (deterministic parser, no LLM): background change or removal,
replace/remove/insert, recolour, restyle, relight, convert style, refine region, outpaint
(extend), upscale, plus exact adjustments ("make it brighter"). The target region comes from your
brush, from GrabCut (background), or from the SD 1.5 attention map of the named word
(approximate). Anything it cannot map reliably is reported as unsupported, with examples.

**Resolution labels.** Every output records its native generation size, whether it was resized
(Lanczos), and whether it was generatively refined (SD 1.5 tiled img2img).

## Status: what is tested and what isn't

| Area | Status |
|---|---|
| Server: routing, metrics, masks, correction/rollback, instruction parser, edits, outpaint, cut-out, tiled refine, image store, adapters registry, pairing, auth, job queue, WebSocket progress, cancellation | **Implemented and tested** (62 tests). Pipeline tests use *tiny randomly initialised* SD 1.5 and PixArt pipelines on CPU, so they prove the code paths, not image quality |
| SD 1.5 adapter: txt2img (5 schedulers), img2img, masked denoising, attention capture and probe, seeds, cancellation | Tested on the tiny pipeline |
| PixArt two-phase encode → cache → denoise | Tested on a tiny pipeline |
| Sana and Würstchen adapters | Implemented, type-checked, **not executed** (no offline tiny Gemma/Würstchen weights). Run `generate --model sana` / `--model wurstchen` first on your machine |
| Real checkpoints, CUDA fp16/bf16, CPU offload, LoRA loading on real weights, real speed and VRAM | **Not run here.** This workspace has no GPU, and Hugging Face downloads were blocked |
| Flutter app | Written for current APIs (Flutter 3.50, file_picker 13, share_plus 13, gal 3, image 4.13). It is syntax-checked and every Flutter/package API was checked against their sources, but it was **not compiled** here (Flutter's SDK host was unreachable). Run `flutter analyze`; a few small fixes may be needed |
| Training pipelines (LoRA/DreamBooth/DPO/distillation), dataset preparation, GenEval/T2I-CompBench benchmarks | **Not in this build.** The app imports and manages adapters trained elsewhere |
| On-device (Android) generation | **Not available.** The app says so; generation runs on your server |

No benchmark numbers, training results or quality claims are included, because none were measured.
Treat Nano Banana–level quality as a target to measure against, not a property of this system.

## Hardware notes (RTX 4050 Laptop, 6 GB VRAM, 16 GB RAM)

These are design expectations, not measurements:
- SD 1.5 (fp16, about 2.5–3 GB with the safety checker) stays fully on the GPU.
- Sana and PixArt: the denoiser goes on the GPU and the text encoder runs on the CPU in bf16. The
  first use of a prompt is slow; repeats hit the embedding cache.
- Würstchen: the prior and decoder are swapped onto the GPU one stage at a time.
- Use `python -m image_engine models plan <key>` for exact download sizes and licences before
  downloading. Sana's weights and the Gemma encoder have their own licence terms.

## API (all under `/v1`, Bearer token except health/pair)

`GET health` · `POST pair` · `GET system` · `GET models` · `GET models/{key}/plan` ·
`POST models/{key}/download|cancel|verify` · `DELETE models/{key}` · `GET/POST/DELETE adapters` ·
`POST images` (upload) · `GET images/{id}` · `GET images/{id}/meta` · `POST generate` ·
`POST edit` (multipart: request JSON + optional mask) · `POST correct` · `POST instructions/parse` ·
`GET jobs/{id}` · `POST jobs/{id}/cancel` · `WS jobs/{id}/events?token=` · `POST feedback` ·
`GET/DELETE devices`.

## Privacy and security

- Images live on the device (app documents folder) and on your server (`~/.acige/outputs`).
  Nothing is uploaded elsewhere.
- Pairing tokens are 256-bit random values; only their SHA-256 is stored. Pairing attempts are
  rate limited (5 per minute).
- Model downloads accept safetensors only (no pickle) and never run remote code. Files are pinned
  to the exact commit and verified by SHA-256.
- Adapter uploads are validated from the safetensors header (names and shapes) without loading
  tensors.
- The SD 1.5 safety checker stays enabled by default (`ACIGE_SD15_SAFETY_CHECKER`).
- The server is HTTP on your LAN. Use `serve --ssl-cert --ssl-key` and an `https://` address on
  networks you don't fully trust.

## Configuration

These environment variables are read by `EngineSettings`: `ACIGE_HOME`, `ACIGE_DEVICE`,
`ACIGE_TEXT_ENCODER_DEVICE`, `ACIGE_LOW_VRAM_THRESHOLD_GB`, `ACIGE_QUALITY_TARGET`,
`ACIGE_MIN_IMPROVEMENT`, `ACIGE_MAX_CORRECTION_ITERATIONS`, `ACIGE_CORRECTION_TIME_BUDGET_S`,
`ACIGE_PORT`, `ACIGE_SD15_SAFETY_CHECKER`.

## Development

```bash
cd server && source .venv/bin/activate
pytest -q          # 62 tests, about 2 minutes on CPU
ruff check image_engine tests && mypy image_engine
```
