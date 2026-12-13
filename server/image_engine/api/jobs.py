"""Single-GPU job queue with real progress events.

Jobs run one at a time on a worker thread (the GPU is a shared, sequential
resource). Progress events come from the pipelines' own step callbacks; ETAs are
computed from measured step rates, never estimated in advance.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import logging
import queue
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from ..core.exceptions import EngineError, GenerationCancelledError

log = logging.getLogger(__name__)

MAX_EVENTS = 400


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error | cancelled
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    result: Any = None
    error: dict[str, str] | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event)
    subscribers: set[asyncio.Queue[dict[str, Any]]] = field(default_factory=set)

    def public(self, with_events: bool = False) -> dict[str, Any]:
        d = {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "result": self.result,
            "error": self.error,
        }
        if with_events:
            d["events"] = [e for e in self.events if "preview" not in e][-50:]
        return d


class JobProgress:
    """ProgressSink implementation that turns callbacks into job events."""

    def __init__(self, job: Job, emit: Callable[[Job, dict[str, Any]], None]) -> None:
        self.job = job
        self.emit = emit
        self.t0 = time.perf_counter()
        self._stage = ""
        self._stage_t0 = self.t0
        self._last_preview = 0.0

    def stage(self, stage: str, message: str = "", **data: Any) -> None:
        self._stage = stage
        self._stage_t0 = time.perf_counter()
        self.emit(self.job, {"type": "stage", "stage": stage, "message": message, "elapsed_s": self._elapsed(), **data})

    def step(self, step: int, total: int, preview: Image.Image | None = None) -> None:
        now = time.perf_counter()
        dt = now - self._stage_t0
        rate = step / dt if dt > 0 else 0.0
        eta = (total - step) / rate if rate > 0 else None
        ev: dict[str, Any] = {
            "type": "step",
            "stage": self._stage,
            "step": step,
            "total": total,
            "elapsed_s": self._elapsed(),
            "stage_eta_s": None if eta is None else round(eta, 1),
        }
        if torch.cuda.is_available():
            ev["vram_gb"] = round(torch.cuda.memory_allocated() / 1024**3, 2)
        if preview is not None and now - self._last_preview > 0.8:
            buf = io.BytesIO()
            preview.convert("RGB").save(buf, "JPEG", quality=70)
            ev["preview"] = base64.b64encode(buf.getvalue()).decode()
            self._last_preview = now
        self.emit(self.job, ev)

    def check_cancelled(self) -> None:
        if self.job.cancel.is_set():
            raise GenerationCancelledError()

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self.t0, 2)


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self._q: queue.Queue[tuple[Job, Callable[[JobProgress], Any]]] = queue.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._run, name="acige-gpu-worker", daemon=True)
        self._worker.start()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def submit(self, kind: str, fn: Callable[[JobProgress], Any]) -> Job:
        job = Job(id=secrets.token_hex(12), kind=kind)
        with self._lock:
            self.jobs[job.id] = job
            self._prune()
        self._emit(job, {"type": "queued", "position": self._q.qsize()})
        self._q.put((job, fn))
        return job

    def _prune(self) -> None:
        done = [j for j in self.jobs.values() if j.finished and time.time() - j.finished > 3600]
        for j in done:
            self.jobs.pop(j.id, None)

    def cancel(self, job_id: str) -> bool:
        job = self.jobs.get(job_id)
        if job is None or job.status in ("done", "error", "cancelled"):
            return False
        job.cancel.set()
        if job.status == "queued":
            job.status = "cancelled"
            job.finished = time.time()
            self._emit(job, {"type": "cancelled"})
        return True

    def subscribe(self, job: Job) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1000)
        for e in job.events:
            q.put_nowait(e)
        job.subscribers.add(q)
        return q

    def unsubscribe(self, job: Job, q: asyncio.Queue[dict[str, Any]]) -> None:
        job.subscribers.discard(q)

    def _emit(self, job: Job, event: dict[str, Any]) -> None:
        event = {"job_id": job.id, "ts": time.time(), **event}
        if "preview" not in event:
            job.events.append(event)
            if len(job.events) > MAX_EVENTS:
                del job.events[: len(job.events) - MAX_EVENTS]
        loop = self._loop
        if loop is None:
            return
        for q in list(job.subscribers):
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._offer, q, event)

    @staticmethod
    def _offer(q: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        with contextlib.suppress(asyncio.QueueFull):
            q.put_nowait(event)

    def _run(self) -> None:
        while True:
            job, fn = self._q.get()
            if job.status == "cancelled":
                continue
            job.status, job.started = "running", time.time()
            self._emit(job, {"type": "started"})
            progress = JobProgress(job, self._emit)
            try:
                job.result = fn(progress)
                job.status = "done"
                self._emit(job, {"type": "done", "result": job.result})
            except GenerationCancelledError:
                job.status = "cancelled"
                self._emit(job, {"type": "cancelled"})
            except EngineError as exc:
                job.status = "error"
                job.error = {"code": exc.code, "message": exc.message}
                self._emit(job, {"type": "error", **job.error})
            except Exception as exc:  # surface unexpected failures instead of hanging the client
                log.exception("job %s failed", job.id)
                job.status = "error"
                job.error = {"code": "internal_error", "message": f"{type(exc).__name__}: {exc}"}
                self._emit(job, {"type": "error", **job.error})
            finally:
                job.finished = time.time()
