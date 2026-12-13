"""Device detection, the single-resident-model policy, and memory profiling."""

from __future__ import annotations

import contextlib
import gc
import logging
import platform
import shutil
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil
import torch

from .configuration import EngineSettings

if TYPE_CHECKING:
    from ..models.base import ImageModel

log = logging.getLogger(__name__)

GB = 1024**3


@dataclass
class DeviceInfo:
    device: str
    gpu_name: str | None
    total_vram_gb: float
    free_vram_gb: float
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    bf16_supported: bool
    torch_version: str
    cuda_version: str | None
    os: str
    cpu: str
    cpu_threads: int


def detect_device(settings: EngineSettings) -> DeviceInfo:
    cuda_ok = torch.cuda.is_available() and settings.device in ("auto", "cuda")
    if settings.device == "cuda" and not torch.cuda.is_available():
        log.warning("ACIGE_DEVICE=cuda but CUDA is not available; falling back to CPU")
    vm = psutil.virtual_memory()
    home = settings.home if settings.home.exists() else Path.home()
    disk = shutil.disk_usage(home).free / GB
    if cuda_ok:
        free, total = torch.cuda.mem_get_info()
        return DeviceInfo(
            device="cuda",
            gpu_name=torch.cuda.get_device_name(0),
            total_vram_gb=total / GB,
            free_vram_gb=free / GB,
            ram_total_gb=vm.total / GB,
            ram_available_gb=vm.available / GB,
            disk_free_gb=disk,
            bf16_supported=torch.cuda.is_bf16_supported(),
            torch_version=torch.__version__,
            cuda_version=torch.version.cuda,
            os=f"{platform.system()} {platform.release()}",
            cpu=platform.processor() or platform.machine(),
            cpu_threads=psutil.cpu_count() or 1,
        )
    return DeviceInfo(
        device="cpu",
        gpu_name=None,
        total_vram_gb=0.0,
        free_vram_gb=0.0,
        ram_total_gb=vm.total / GB,
        ram_available_gb=vm.available / GB,
        disk_free_gb=disk,
        bf16_supported=False,
        torch_version=torch.__version__,
        cuda_version=None,
        os=f"{platform.system()} {platform.release()}",
        cpu=platform.processor() or platform.machine(),
        cpu_threads=psutil.cpu_count() or 1,
    )


@dataclass
class RuntimeContext:
    """Everything a model adapter needs to decide how to place itself."""

    device: str
    dtype: torch.dtype
    low_vram: bool
    text_encoder_device: str
    bf16: bool
    total_vram_gb: float
    cache_dir: Path
    settings: EngineSettings

    @property
    def is_cuda(self) -> bool:
        return self.device == "cuda"


def build_context(settings: EngineSettings, info: DeviceInfo) -> RuntimeContext:
    cuda = info.device == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    low_vram = cuda and info.total_vram_gb < settings.low_vram_threshold_gb
    te = settings.text_encoder_device
    if te == "auto":
        te = "cuda" if cuda and info.total_vram_gb >= 12 else "cpu"
    if te == "cuda" and not cuda:
        te = "cpu"
    return RuntimeContext(
        device=info.device,
        dtype=dtype,
        low_vram=low_vram,
        text_encoder_device=te,
        bf16=info.bf16_supported,
        total_vram_gb=info.total_vram_gb,
        cache_dir=settings.cache_dir,
        settings=settings,
    )


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@dataclass
class ResourceSample:
    peak_vram_gb: float = 0.0
    peak_ram_gb: float = 0.0
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryManager:
    """Keeps at most one model resident and measures peak memory per job."""

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self.info = detect_device(settings)
        self.ctx = build_context(settings, self.info)
        self._resident: ImageModel | None = None
        self._lock = threading.RLock()

    def refresh(self) -> DeviceInfo:
        self.info = detect_device(self.settings)
        return self.info

    @property
    def resident(self) -> str | None:
        return self._resident.key if self._resident else None

    def activate(self, model: ImageModel) -> None:
        """Load ``model`` after unloading whatever else is resident."""
        with self._lock:
            if self._resident is model and model.is_loaded:
                return
            if self._resident is not None and self._resident is not model:
                log.info("unloading %s to make room for %s", self._resident.key, model.key)
                self._resident.unload()
                self._resident = None
                free_memory()
            model.load(self.ctx)
            self._resident = model

    def release(self) -> None:
        with self._lock:
            if self._resident is not None:
                self._resident.unload()
                self._resident = None
            free_memory()

    @contextlib.contextmanager
    def track(self) -> Iterator[ResourceSample]:
        sample = ResourceSample()
        proc = psutil.Process()
        stop = threading.Event()
        peak_ram = [proc.memory_info().rss]

        def poll() -> None:
            while not stop.wait(0.25):
                with contextlib.suppress(psutil.Error):
                    peak_ram[0] = max(peak_ram[0], proc.memory_info().rss)

        t = threading.Thread(target=poll, daemon=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        t.start()
        try:
            yield sample
        finally:
            stop.set()
            t.join(timeout=1)
            sample.seconds = time.perf_counter() - t0
            sample.peak_ram_gb = peak_ram[0] / GB
            if torch.cuda.is_available():
                sample.peak_vram_gb = torch.cuda.max_memory_allocated() / GB
