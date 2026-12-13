"""Command-line interface: ``python -m image_engine <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import os
import socket
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from .core.configuration import EngineSettings, GenerationMode
from .core.exceptions import EngineError
from .core.model_registry import MODEL_KEYS, MODEL_SPECS


class ConsoleProgress:
    def __init__(self) -> None:
        self._last = ""

    def stage(self, stage: str, message: str = "", **data: Any) -> None:
        print(f"\n[{stage}] {message}", flush=True)

    def step(self, step: int, total: int, preview: Any = None) -> None:
        bar = "#" * int(30 * step / max(1, total))
        print(f"\r  {bar:<30} {step}/{total}", end="", flush=True)

    def check_cancelled(self) -> None:
        return None


def _engine() -> Any:
    from .core.orchestrator import Engine

    return Engine.create(hf_token=os.environ.get("HF_TOKEN"))


def cmd_doctor(_a: argparse.Namespace) -> int:
    import diffusers
    import torch

    from .core.memory_manager import build_context, detect_device

    s = EngineSettings()
    s.ensure_dirs()
    info = detect_device(s)
    ctx = build_context(s, info)
    print(f"ACIGE home:        {s.home}")
    print(f"torch / diffusers: {torch.__version__} / {diffusers.__version__}")
    print(f"device:            {info.device} {info.gpu_name or ''}")
    print(f"VRAM total/free:   {info.total_vram_gb:.1f} / {info.free_vram_gb:.1f} GB")
    print(f"RAM total/avail:   {info.ram_total_gb:.1f} / {info.ram_available_gb:.1f} GB")
    print(f"disk free:         {info.disk_free_gb:.1f} GB")
    print(f"bf16:              {info.bf16_supported}")
    print(f"low-VRAM policy:   {ctx.low_vram}  text encoders on: {ctx.text_encoder_device}")
    from .core.model_registry import ModelStore

    store = ModelStore(s.models_dir, s.state_dir)
    for k in MODEL_KEYS:
        print(f"  {k:10s} {'installed' if store.is_installed(k) else 'not installed'}")
    if info.device == "cpu":
        print("WARNING: no CUDA GPU detected - generation will run on the CPU and be very slow.")
    if info.ram_total_gb < 15:
        print("NOTE: PixArt's T5-XXL encoder needs ~10 GB free RAM on CPU; it will be skipped by the router.")
    return 0


def cmd_models(a: argparse.Namespace) -> int:
    from .core.model_registry import ModelStore

    s = EngineSettings()
    s.ensure_dirs()
    store = ModelStore(s.models_dir, s.state_dir, token=os.environ.get("HF_TOKEN"))
    keys = [a.key] if getattr(a, "key", None) else list(MODEL_KEYS)
    if a.action == "list":
        for k in MODEL_KEYS:
            sp = MODEL_SPECS[k]
            state = "installed" if store.is_installed(k) else "-"
            print(
                f"{k:10s} {sp.display_name:22s} {state:10s} {store.installed_bytes(k) / 1e9:6.2f} GB  "
                f"{', '.join(r.repo_id for r in sp.repos)}"
            )
        return 0
    if a.action == "plan":
        for k in keys:
            for p in store.plan(k):  # type: ignore[arg-type]
                print(
                    f"{k}: {p.repo_id}@{p.commit[:10]} variant={p.use_variant} license={p.license} "
                    f"files={len(p.files)} size={p.total_bytes / 1e9:.2f} GB gated={p.gated}"
                )
        return 0
    if a.action == "download":
        for k in keys:
            print(f"Downloading {MODEL_SPECS[k].display_name} ...")  # type: ignore[index]
            store.download(
                k,
                on_progress=lambda pr: print(  # type: ignore[arg-type]
                    f"\r  {pr.state} {pr.bytes_done / 1e9:.2f}/{pr.bytes_total / 1e9:.2f} GB", end="", flush=True
                ),
            )
            print()
        return 0
    if a.action == "verify":
        bad = 0
        for k in keys:
            if not store.is_installed(k):  # type: ignore[arg-type]
                print(f"{k}: not installed")
                continue
            problems = store.verify(k, full=True)  # type: ignore[arg-type]
            print(f"{k}: {'OK' if not problems else 'FAILED: ' + '; '.join(problems[:5])}")
            bad += bool(problems)
        return 1 if bad else 0
    if a.action == "delete":
        for k in keys:
            store.delete(k)  # type: ignore[arg-type]
            print(f"deleted {k}")
        return 0
    return 2


def cmd_generate(a: argparse.Namespace) -> int:
    from .core.schemas import GenerationRequest

    eng = _engine()
    req = GenerationRequest(
        prompt=a.prompt,
        negative_prompt=a.negative or "",
        model=a.model,
        mode=GenerationMode(a.mode),
        aspect_ratio=a.aspect,
        num_images=a.n,
        steps=a.steps,
        guidance=a.guidance,
        seed=a.seed,
        output_long_side=a.size,
    )
    res = eng.generate(req, ConsoleProgress())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for im in res["images"]:
        dst = out / f"{im['id']}.png"
        Image.open(eng.images.path(im["id"])).save(dst)
        print(f"\nsaved {dst}  model={im['model']} seed={im['seed']} score={im['quality']['rank_score']:.3f}")
    if a.json:
        print(json.dumps(res, indent=2, default=str))
    return 0


def cmd_correct(a: argparse.Namespace) -> int:
    from .core.schemas import CorrectRequest

    eng = _engine()
    iid = eng.images.import_image(Image.open(a.image).convert("RGB"))
    mask = Image.open(a.mask) if a.mask else None
    res = eng.correct(
        CorrectRequest(image_id=iid, prompt=a.prompt or "", iterations=a.iterations), mask, ConsoleProgress()
    )
    dst = Path(a.out)
    Image.open(eng.images.path(res["images"][0]["id"])).save(dst)
    print(f"\nsaved {dst}; stop reason: {res['correction']['stop_reason']}")
    for s in res["correction"]["steps"]:
        print(
            f"  it{s['iteration']} {s['strategy']:<22} {s['score_before']:.3f} -> {s['score_after']} "
            f"{'ACCEPTED' if s['accepted'] else 'rolled back'} ({s['reason']})"
        )
    return 0


def cmd_edit(a: argparse.Namespace) -> int:
    from .core.schemas import EditRequest

    eng = _engine()
    iid = eng.images.import_image(Image.open(a.image).convert("RGB"))
    mask = Image.open(a.mask) if a.mask else None
    res = eng.edit(
        EditRequest(image_id=iid, instruction=a.instruction, context_prompt=a.prompt or ""), mask, ConsoleProgress()
    )
    Image.open(eng.images.path(res["images"][0]["id"])).save(a.out)
    print(f"\nsaved {a.out}; plan: {res['plan']['op']}")
    return 0


def _lan_ips() -> list[str]:
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent for UDP connect
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    ips.discard("0.0.0.0")
    return sorted(ips) or ["127.0.0.1"]


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from .api.app import create_app
    from .api.auth import PairingManager

    eng = _engine()
    pairing = PairingManager(eng.settings.state_dir, eng.settings.pairing_code_ttl_s)
    app = create_app(eng, pairing)
    host, port = a.host or eng.settings.host, a.port or eng.settings.port
    print("=" * 60)
    print(" ACIGE local server")
    for ip in _lan_ips():
        print(f"   address:      http://{ip}:{port}")
    print(
        f"   pairing code: {pairing.current_code()}   (valid {eng.settings.pairing_code_ttl_s // 60} min;"
        " a new one is printed after each pairing)"
    )
    print("=" * 60)
    uvicorn.run(app, host=host, port=port, log_level="info", ssl_certfile=a.ssl_cert, ssl_keyfile=a.ssl_key)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.environ.get("ACIGE_LOG", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    p = argparse.ArgumentParser(prog="image_engine", description="ACIGE four-model image engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor", help="check hardware, software and installed models").set_defaults(fn=cmd_doctor)
    m = sub.add_parser("models", help="list / plan / download / verify / delete models")
    m.add_argument("action", choices=["list", "plan", "download", "verify", "delete"])
    m.add_argument("key", nargs="?", choices=list(MODEL_KEYS))
    m.set_defaults(fn=cmd_models)
    g = sub.add_parser("generate", help="generate images")
    g.add_argument("--prompt", required=True)
    g.add_argument("--negative")
    g.add_argument("--model", default="auto", choices=["auto", *MODEL_KEYS])
    g.add_argument("--mode", default="balanced", choices=[x.value for x in GenerationMode])
    g.add_argument("--aspect", default="1:1")
    g.add_argument("--size", type=int, help="output long side in px (512..4096)")
    g.add_argument("--n", type=int, default=1)
    g.add_argument("--steps", type=int)
    g.add_argument("--guidance", type=float)
    g.add_argument("--seed", type=int)
    g.add_argument("--out", default="outputs")
    g.add_argument("--json", action="store_true")
    g.set_defaults(fn=cmd_generate)
    c = sub.add_parser("correct", help="run the correction loop on an image")
    c.add_argument("--image", required=True)
    c.add_argument("--mask")
    c.add_argument("--prompt")
    c.add_argument("--iterations", type=int, default=3)
    c.add_argument("--out", default="corrected.png")
    c.set_defaults(fn=cmd_correct)
    e = sub.add_parser("edit", help="apply an edit instruction")
    e.add_argument("--image", required=True)
    e.add_argument("--instruction", required=True)
    e.add_argument("--mask")
    e.add_argument("--prompt")
    e.add_argument("--out", default="edited.png")
    e.set_defaults(fn=cmd_edit)
    sv = sub.add_parser("serve", help="run the local server for the app")
    sv.add_argument("--host")
    sv.add_argument("--port", type=int)
    sv.add_argument("--ssl-cert")
    sv.add_argument("--ssl-key")
    sv.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    try:
        return int(a.fn(a))
    except EngineError as exc:
        print(f"error [{exc.code}]: {exc.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
