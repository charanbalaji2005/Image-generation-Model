"""The four supported architectures and the download / verification manager.

Exactly four architectures are registered. Each may span several Hugging Face
repositories (Würstchen's prior and decoder live in separate repositories).
Sizes are never guessed: a download plan is built from the Hub's file metadata,
storage is checked against it, and a lock file records the resolved commit,
every file's size and its SHA-256 (LFS) or git blob SHA-1 so ``verify`` can
re-check integrity offline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from .exceptions import DownloadError, InsufficientResourcesError, ModelNotInstalledError

log = logging.getLogger(__name__)

ModelKey = Literal["sd15", "sana", "pixart", "wurstchen"]
MODEL_KEYS: tuple[ModelKey, ...] = ("sd15", "sana", "pixart", "wurstchen")

WEIGHT_EXTS = (".safetensors", ".bin", ".pth", ".ckpt", ".pt")
META_EXTS = (".json", ".txt", ".model")


class RepoSpec(BaseModel):
    role: str
    repo_id: str
    revision: str = "main"
    variant: str | None = None


class ModelSpec(BaseModel):
    key: ModelKey
    display_name: str
    architecture: str
    repos: list[RepoSpec]
    license_hint: str
    native_resolution: int
    resolution_multiple: int
    min_resolution: int
    max_native_resolution: int
    default_steps: int
    default_guidance: float
    schedulers: list[str]
    capabilities: list[str]
    text_encoder: str
    notes: str


MODEL_SPECS: dict[ModelKey, ModelSpec] = {
    "sd15": ModelSpec(
        key="sd15",
        display_name="Stable Diffusion 1.5",
        architecture="UNet latent diffusion (epsilon prediction)",
        repos=[RepoSpec(role="main", repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5", variant="fp16")],
        license_hint="creativeml-openrail-m",
        native_resolution=512,
        resolution_multiple=32,
        min_resolution=256,
        max_native_resolution=768,
        default_steps=28,
        default_guidance=7.0,
        schedulers=["dpmpp_2m_karras", "euler", "euler_a", "ddim", "unipc"],
        capabilities=["txt2img", "img2img", "masked", "lora", "attention_maps", "tiled_refine"],
        text_encoder="CLIP ViT-L/14 text tower",
        notes="Primary generator and the only model used for masked/regional correction.",
    ),
    "sana": ModelSpec(
        key="sana",
        display_name="Sana 0.6B",
        architecture="Linear-attention diffusion transformer, DC-AE 32x autoencoder (flow matching)",
        repos=[RepoSpec(role="main", repo_id="Efficient-Large-Model/Sana_600M_1024px_diffusers", variant="fp16")],
        license_hint="see model card (NVIDIA research license; Gemma terms for the text encoder)",
        native_resolution=1024,
        resolution_multiple=32,
        min_resolution=512,
        max_native_resolution=2048,
        default_steps=20,
        default_guidance=4.5,
        schedulers=["native"],
        capabilities=["txt2img", "lora"],
        text_encoder="Gemma-2 2B (large: encoded once, then unloaded)",
        notes="Efficient high-resolution generation. No img2img pipeline in Diffusers: used for alternatives.",
    ),
    "pixart": ModelSpec(
        key="pixart",
        display_name="PixArt-Alpha",
        architecture="Diffusion transformer (DiT) with T5 conditioning",
        repos=[RepoSpec(role="main", repo_id="PixArt-alpha/PixArt-XL-2-1024-MS")],
        license_hint="openrail++",
        native_resolution=1024,
        resolution_multiple=8,
        min_resolution=512,
        max_native_resolution=1024,
        default_steps=20,
        default_guidance=4.5,
        schedulers=["dpmpp_2m", "euler", "ddim"],
        capabilities=["txt2img"],
        text_encoder="T5-v1.1-XXL (very large: encoded on CPU by default, then unloaded)",
        notes="Composition-oriented alternative generator. No img2img or LoRA loader in Diffusers.",
    ),
    "wurstchen": ModelSpec(
        key="wurstchen",
        display_name="Würstchen v2",
        architecture="Two-stage compressed latent diffusion (42x spatial compression)",
        repos=[
            RepoSpec(role="prior", repo_id="warp-ai/wuerstchen-prior"),
            RepoSpec(role="decoder", repo_id="warp-ai/wuerstchen"),
        ],
        license_hint="mit",
        native_resolution=1024,
        resolution_multiple=128,
        min_resolution=512,
        max_native_resolution=1536,
        default_steps=30,
        default_guidance=4.0,
        schedulers=["native"],
        capabilities=["txt2img"],
        text_encoder="CLIP text encoders (prior and decoder)",
        notes="Fast compressed-latent alternative generator. Diffusers marks this pipeline deprecated; "
        "it is pinned and still supported in the tested version.",
    ),
}


# --------------------------------------------------------------------------- planning


@dataclass
class PlannedFile:
    path: str
    size: int
    sha256: str | None
    git_sha1: str | None


@dataclass
class RepoPlan:
    role: str
    repo_id: str
    revision: str
    commit: str
    use_variant: str | None
    license: str | None
    gated: bool
    files: list[PlannedFile] = field(default_factory=list)

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)


def _is_variant_file(name: str, variant: str) -> bool:
    return f".{variant}." in name or f".{variant}-" in name


def select_files(siblings: list[tuple[str, int]], variant: str | None) -> tuple[list[str], str | None]:
    """Choose the files to download from a Diffusers-format repository.

    Root-level single-file checkpoints are skipped. For every component folder
    the variant (e.g. fp16) safetensors are preferred; the variant is used only
    when *every* component offers it, because Diffusers loads one variant per
    pipeline. Pickle-only components are rejected.
    """
    folders: dict[str, list[str]] = {}
    meta: list[str] = []
    for name, _size in siblings:
        if "/" not in name:
            if name.endswith(".json"):
                meta.append(name)
            continue
        if name.endswith(META_EXTS):
            meta.append(name)
            continue
        if name.endswith(WEIGHT_EXTS):
            folders.setdefault(name.rsplit("/", 1)[0], []).append(name)

    def safetensors(files: list[str], want_variant: str | None) -> list[str]:
        out = [f for f in files if f.endswith(".safetensors")]
        if want_variant:
            return [f for f in out if _is_variant_file(f, want_variant)]
        out = [f for f in out if not any(_is_variant_file(f, v) for v in ("fp16", "bf16", "fp32"))]
        return out

    use_variant = variant
    if variant and not all(safetensors(files, variant) for files in folders.values()):
        use_variant = None
    chosen: list[str] = []
    for folder, files in sorted(folders.items()):
        picked = safetensors(files, use_variant)
        if not picked:
            raise DownloadError(
                f"Component '{folder}' has no safetensors weights; refusing to download pickle weights."
            )
        chosen.extend(picked)
    return sorted(set(meta)) + sorted(chosen), use_variant


def plan_repo(spec: RepoSpec, token: str | None = None) -> RepoPlan:
    from huggingface_hub import HfApi

    try:
        info = HfApi().model_info(spec.repo_id, revision=spec.revision, files_metadata=True, token=token)
    except Exception as exc:  # network, auth, 404
        raise DownloadError(f"Could not read metadata for {spec.repo_id}: {exc}") from exc
    siblings = info.siblings or []
    pairs = [(s.rfilename, int(s.size or 0)) for s in siblings]
    names, use_variant = select_files(pairs, spec.variant)
    by_name = {s.rfilename: s for s in siblings}
    files: list[PlannedFile] = []
    for n in names:
        s = by_name[n]
        lfs = getattr(s, "lfs", None)
        sha256 = None
        if lfs is not None:
            sha256 = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
        files.append(PlannedFile(path=n, size=int(s.size or 0), sha256=sha256, git_sha1=getattr(s, "blob_id", None)))
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    license_ = None
    if card is not None:
        license_ = card.get("license") if isinstance(card, dict) else getattr(card, "license", None)
    return RepoPlan(
        role=spec.role,
        repo_id=spec.repo_id,
        revision=spec.revision,
        commit=str(info.sha),
        use_variant=use_variant,
        license=str(license_) if license_ else None,
        gated=bool(getattr(info, "gated", False)),
        files=files,
    )


# --------------------------------------------------------------------------- store


class DownloadProgress(BaseModel):
    key: str
    state: Literal["idle", "planning", "downloading", "verifying", "done", "error"] = "idle"
    bytes_done: int = 0
    bytes_total: int = 0
    message: str = ""
    started_at: float | None = None


def _dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


class ModelStore:
    """Installs, verifies and deletes model files under ``models_dir``."""

    def __init__(self, models_dir: Path, state_dir: Path, token: str | None = None) -> None:
        self.models_dir = models_dir
        self.state_dir = state_dir
        self.token = token
        self._progress: dict[str, DownloadProgress] = {k: DownloadProgress(key=k) for k in MODEL_KEYS}
        self._lock = threading.Lock()
        self._cancel: dict[str, threading.Event] = {}

    # paths -----------------------------------------------------------------
    def model_dir(self, key: ModelKey) -> Path:
        return self.models_dir / key

    def repo_dir(self, key: ModelKey, role: str) -> Path:
        return self.model_dir(key) / role

    def lock_path(self, key: ModelKey) -> Path:
        return self.model_dir(key) / "acige.lock.json"

    def read_lock(self, key: ModelKey) -> dict[str, Any] | None:
        p = self.lock_path(key)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def is_installed(self, key: ModelKey) -> bool:
        lock = self.read_lock(key)
        return bool(lock and lock.get("complete"))

    def require(self, key: ModelKey) -> dict[str, Any]:
        lock = self.read_lock(key)
        if not lock or not lock.get("complete"):
            raise ModelNotInstalledError(
                f"{MODEL_SPECS[key].display_name} is not installed. Run: python -m image_engine models download {key}"
            )
        return lock

    def variant_for(self, key: ModelKey, role: str) -> str | None:
        lock = self.require(key)
        for r in lock["repos"]:
            if r["role"] == role:
                return r.get("use_variant")
        return None

    def installed_bytes(self, key: ModelKey) -> int:
        return _dir_size(self.model_dir(key))

    def progress(self, key: ModelKey) -> DownloadProgress:
        with self._lock:
            return self._progress[key].model_copy()

    def _set(self, key: ModelKey, **kw: Any) -> None:
        with self._lock:
            self._progress[key] = self._progress[key].model_copy(update=kw)

    # planning --------------------------------------------------------------
    def plan(self, key: ModelKey) -> list[RepoPlan]:
        return [plan_repo(r, self.token) for r in MODEL_SPECS[key].repos]

    # download --------------------------------------------------------------
    def download(self, key: ModelKey, on_progress: Callable[[DownloadProgress], None] | None = None) -> None:
        from huggingface_hub import snapshot_download

        spec = MODEL_SPECS[key]
        cancel = self._cancel.setdefault(key, threading.Event())
        cancel.clear()
        self._set(key, state="planning", message="Reading repository metadata", started_at=time.time())
        try:
            plans = self.plan(key)
            total = sum(p.total_bytes for p in plans)
            already = self.installed_bytes(key)
            free = shutil.disk_usage(self.models_dir if self.models_dir.exists() else Path.home()).free
            needed = max(0, total - already)
            if needed > free - (2 << 30):
                raise InsufficientResourcesError(
                    f"{spec.display_name} needs {needed / 1e9:.1f} GB more disk space; "
                    f"{free / 1e9:.1f} GB free (2 GB reserve kept)."
                )
            self._set(key, state="downloading", bytes_total=total, message="Downloading")
            done = threading.Event()

            def monitor() -> None:
                while not done.wait(1.0):
                    self._set(key, bytes_done=min(total, self.installed_bytes(key)))
                    if on_progress:
                        on_progress(self.progress(key))

            t = threading.Thread(target=monitor, daemon=True)
            t.start()
            try:
                for plan in plans:
                    if cancel.is_set():
                        raise DownloadError("Download cancelled")
                    target = self.repo_dir(key, plan.role)
                    target.mkdir(parents=True, exist_ok=True)
                    # Pin to the exact commit read during planning so the lock matches the files.
                    snapshot_download(
                        plan.repo_id,
                        revision=plan.commit,
                        local_dir=str(target),
                        allow_patterns=[f.path for f in plan.files],
                        token=self.token,
                    )
            finally:
                done.set()
                t.join(timeout=2)
            self._set(key, state="verifying", message="Verifying checksums")
            lock = {
                "key": key,
                "complete": False,
                "downloaded_at": datetime.now(UTC).isoformat(),
                "repos": [
                    {
                        "role": p.role,
                        "repo_id": p.repo_id,
                        "requested_revision": p.revision,
                        "commit": p.commit,
                        "use_variant": p.use_variant,
                        "license": p.license,
                        "gated": p.gated,
                        "total_bytes": p.total_bytes,
                        "files": [f.__dict__ for f in p.files],
                    }
                    for p in plans
                ],
            }
            self.lock_path(key).write_text(json.dumps(lock, indent=2), encoding="utf-8")
            problems = self.verify(key, full=True)
            if problems:
                raise DownloadError("Integrity check failed: " + "; ".join(problems[:5]))
            lock["complete"] = True
            self.lock_path(key).write_text(json.dumps(lock, indent=2), encoding="utf-8")
            self._set(key, state="done", bytes_done=total, message="Installed and verified")
        except Exception as exc:
            self._set(key, state="error", message=str(exc))
            log.exception("download failed for %s", key)
            raise
        finally:
            if on_progress:
                on_progress(self.progress(key))

    def cancel_download(self, key: ModelKey) -> None:
        self._cancel.setdefault(key, threading.Event()).set()

    # verification ----------------------------------------------------------
    def verify(self, key: ModelKey, full: bool = True) -> list[str]:
        """Return a list of problems (empty when everything matches the lock)."""
        lock = self.read_lock(key)
        if lock is None:
            return ["not installed"]
        problems: list[str] = []
        for repo in lock["repos"]:
            base = self.repo_dir(key, repo["role"])
            for f in repo["files"]:
                p = base / f["path"]
                if not p.exists():
                    problems.append(f"missing {repo['role']}/{f['path']}")
                    continue
                if f["size"] and p.stat().st_size != f["size"]:
                    problems.append(f"size mismatch {f['path']}")
                    continue
                if not full:
                    continue
                if f.get("sha256"):
                    if _sha256(p) != f["sha256"]:
                        problems.append(f"sha256 mismatch {f['path']}")
                elif f.get("git_sha1") and p.stat().st_size < (50 << 20) and _git_sha1(p) != f["git_sha1"]:
                    problems.append(f"checksum mismatch {f['path']}")
        return problems

    def delete(self, key: ModelKey) -> None:
        d = self.model_dir(key)
        if d.exists():
            shutil.rmtree(d)
        self._set(key, state="idle", bytes_done=0, bytes_total=0, message="")
