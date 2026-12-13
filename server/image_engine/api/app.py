"""FastAPI server used by the Flutter app (local Wi-Fi / localhost only)."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import tempfile
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, ValidationError
from starlette.websockets import WebSocketDisconnect

from .. import __version__
from ..core.exceptions import EngineError, InvalidRequestError
from ..core.model_registry import MODEL_KEYS, ModelKey
from ..core.orchestrator import Engine
from ..core.schemas import CorrectRequest, EditRequest, GenerationRequest
from ..generation.instructions import EXAMPLES, parse_instruction
from .auth import Device, PairingManager
from .jobs import JobManager

log = logging.getLogger(__name__)

MAX_UPLOAD = 30 * 1024 * 1024
MAX_SIDE = 4096


class PairBody(BaseModel):
    code: str = Field(min_length=6, max_length=6)
    device_name: str = Field(default="device", max_length=60)


class ParseBody(BaseModel):
    instruction: str = Field(max_length=500)
    has_mask: bool = False


class FeedbackBody(BaseModel):
    image_id: str
    favourite: bool


STATUS = {
    "model_not_installed": 409,
    "unsupported_operation": 422,
    "insufficient_resources": 507,
    "adapter_incompatible": 422,
    "invalid_request": 400,
    "download_failed": 502,
    "cancelled": 409,
}


async def _read_image(upload: UploadFile, max_bytes: int = MAX_UPLOAD) -> Image.Image:
    data = await upload.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise InvalidRequestError("upload too large")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidRequestError("not a supported image") from exc
    return img


def current_device(request: Request, authorization: Annotated[str | None, Header()] = None) -> Device:
    token = authorization[7:] if authorization and authorization.lower().startswith("bearer ") else None
    dev = request.app.state.pairing.verify(token)
    if dev is None:
        raise HTTPException(status_code=401, detail="pair this device first")
    return dev


# Module level so FastAPI can resolve the annotation (this module uses postponed annotations).
Auth = Annotated[Device, Depends(current_device)]


def create_app(engine: Engine | None = None, pairing: PairingManager | None = None) -> FastAPI:
    engine = engine or Engine.create()
    pairing = pairing or PairingManager(engine.settings.state_dir, engine.settings.pairing_code_ttl_s)
    jobs = JobManager()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        jobs.bind_loop(asyncio.get_running_loop())
        yield
        engine.memory.release()

    app = FastAPI(title="ACIGE local server", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.engine = engine
    app.state.pairing = pairing
    app.state.jobs = jobs

    @app.exception_handler(EngineError)
    async def _engine_error(_req: Request, exc: EngineError) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": exc.code, "message": exc.message}}, status_code=STATUS.get(exc.code, 500)
        )

    # ------------------------------------------------------------ public
    @app.get("/v1/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "name": "ACIGE", "version": __version__, "pairing_required": True}

    @app.post("/v1/pair")
    def pair(body: PairBody) -> dict[str, Any]:
        try:
            res = pairing.pair(body.code, body.device_name)
        except PermissionError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        if res is None:
            raise HTTPException(status_code=403, detail="wrong or expired pairing code")
        dev, token = res
        log.info("paired device %s (%s); new pairing code: %s", dev.name, dev.id, pairing.current_code())
        return {"token": token, "device_id": dev.id}

    # ------------------------------------------------------------ system / models
    @app.get("/v1/system")
    def system(_d: Auth) -> dict[str, Any]:
        return engine.system_report()

    @app.get("/v1/models")
    def models(_d: Auth) -> list[dict[str, Any]]:
        return engine.model_report()

    def _key(key: str) -> ModelKey:
        if key not in MODEL_KEYS:
            raise HTTPException(404, "unknown model")
        return key  # type: ignore[return-value]

    @app.get("/v1/models/{key}/plan")
    def plan(key: str, _d: Auth) -> dict[str, Any]:
        plans = engine.store.plan(_key(key))
        return {
            "repos": [
                {
                    "repo": p.repo_id,
                    "commit": p.commit,
                    "variant": p.use_variant,
                    "license": p.license,
                    "gated": p.gated,
                    "files": len(p.files),
                    "bytes": p.total_bytes,
                }
                for p in plans
            ],
            "total_bytes": sum(p.total_bytes for p in plans),
        }

    @app.post("/v1/models/{key}/download")
    def download(key: str, _d: Auth) -> dict[str, Any]:
        k = _key(key)
        if engine.store.progress(k).state in ("planning", "downloading", "verifying"):
            return {"started": False, "reason": "already running"}

        def run() -> None:
            with contextlib.suppress(Exception):  # state and message are recorded in the store
                engine.store.download(k)

        threading.Thread(target=run, name=f"download-{k}", daemon=True).start()
        return {"started": True}

    @app.post("/v1/models/{key}/cancel")
    def cancel_download(key: str, _d: Auth) -> dict[str, Any]:
        engine.store.cancel_download(_key(key))
        return {"ok": True}

    @app.post("/v1/models/{key}/verify")
    def verify(key: str, _d: Auth) -> dict[str, Any]:
        problems = engine.store.verify(_key(key), full=True)
        return {"ok": not problems, "problems": problems}

    @app.delete("/v1/models/{key}")
    def delete_model(key: str, _d: Auth) -> dict[str, Any]:
        k = _key(key)
        if engine.memory.resident == k:
            engine.memory.release()
        engine.store.delete(k)
        return {"ok": True}

    @app.post("/v1/models/release")
    def release(_d: Auth) -> dict[str, Any]:
        engine.memory.release()
        return {"ok": True}

    # ------------------------------------------------------------ adapters
    @app.get("/v1/adapters")
    def adapters(_d: Auth) -> list[dict[str, Any]]:
        return [a.__dict__ for a in engine.adapters.list()]

    @app.post("/v1/adapters")
    async def add_adapter(
        _d: Auth, name: Annotated[str, Form()], file: Annotated[UploadFile, File()]
    ) -> dict[str, Any]:
        engine.settings.adapters_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=engine.settings.adapters_dir, suffix=".upload", delete=False) as tmp:
            size = 0
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > (1 << 30):
                    tmp.close()
                    Path(tmp.name).unlink(missing_ok=True)
                    raise InvalidRequestError("adapter larger than 1 GB")
                tmp.write(chunk)
        try:
            info = engine.adapters.add(name, Path(tmp.name))
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return info.__dict__

    @app.delete("/v1/adapters/{name}")
    def delete_adapter(name: str, _d: Auth) -> dict[str, Any]:
        engine.adapters.delete(name)
        return {"ok": True}

    # ------------------------------------------------------------ images
    @app.post("/v1/images")
    async def upload_image(_d: Auth, file: Annotated[UploadFile, File()]) -> dict[str, Any]:
        img = await _read_image(file)
        img = img.convert("RGB")
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        iid = engine.images.import_image(img)
        return {"id": iid, "width": img.width, "height": img.height}

    @app.get("/v1/images/{image_id}")
    def get_image(image_id: str, _d: Auth) -> FileResponse:
        p = engine.images.path(image_id)
        if not p.exists():
            raise HTTPException(404, "not found")
        return FileResponse(p, media_type="image/png")

    @app.get("/v1/images/{image_id}/meta")
    def get_meta(image_id: str, _d: Auth) -> dict[str, Any]:
        return engine.images.meta(image_id)

    @app.delete("/v1/images/{image_id}")
    def delete_image(image_id: str, _d: Auth) -> dict[str, Any]:
        engine.images.delete(image_id)
        return {"ok": True}

    # ------------------------------------------------------------ generation jobs
    @app.post("/v1/generate")
    def generate(req: GenerationRequest, _d: Auth) -> dict[str, Any]:
        job = jobs.submit("generate", lambda p: engine.generate(req, p))
        return {"job_id": job.id}

    def _parse_json(model: type[BaseModel], raw: str) -> Any:
        try:
            return model.model_validate(json.loads(raw))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(422, f"invalid request: {exc}") from exc

    @app.post("/v1/edit")
    async def edit(
        _d: Auth, request: Annotated[str, Form()], mask: Annotated[UploadFile | None, File()] = None
    ) -> dict[str, Any]:
        req: EditRequest = _parse_json(EditRequest, request)
        m = await _read_image(mask, 10 * 1024 * 1024) if mask is not None else None
        job = jobs.submit("edit", lambda p: engine.edit(req, m, p))
        return {"job_id": job.id}

    @app.post("/v1/correct")
    async def correct(
        _d: Auth, request: Annotated[str, Form()], mask: Annotated[UploadFile | None, File()] = None
    ) -> dict[str, Any]:
        req: CorrectRequest = _parse_json(CorrectRequest, request)
        m = await _read_image(mask, 10 * 1024 * 1024) if mask is not None else None
        job = jobs.submit("correct", lambda p: engine.correct(req, m, p))
        return {"job_id": job.id}

    @app.post("/v1/instructions/parse")
    def parse(body: ParseBody, _d: Auth) -> dict[str, Any]:
        return parse_instruction(body.instruction, has_mask=body.has_mask).as_dict()

    @app.get("/v1/instructions/examples")
    def examples(_d: Auth) -> list[str]:
        return EXAMPLES

    @app.post("/v1/feedback")
    def feedback(body: FeedbackBody, _d: Auth) -> dict[str, Any]:
        meta = engine.images.meta(body.image_id)
        if meta.get("model") in MODEL_KEYS:
            from ..core.model_router import analyze_prompt

            cat = analyze_prompt(meta.get("prompt", "")).category
            engine.router.stats.favourite(meta["model"], cat, 1 if body.favourite else -1)
        return {"ok": True}

    @app.get("/v1/jobs/{job_id}")
    def job_status(job_id: str, _d: Auth) -> dict[str, Any]:
        job = jobs.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "unknown job")
        return job.public(with_events=True)

    @app.post("/v1/jobs/{job_id}/cancel")
    def job_cancel(job_id: str, _d: Auth) -> dict[str, Any]:
        return {"ok": jobs.cancel(job_id)}

    @app.websocket("/v1/jobs/{job_id}/events")
    async def job_events(ws: WebSocket, job_id: str, token: Annotated[str, Query()] = "") -> None:
        if pairing.verify(token) is None:
            await ws.close(code=4401)
            return
        job = jobs.jobs.get(job_id)
        if job is None:
            await ws.close(code=4404)
            return
        await ws.accept()
        q = jobs.subscribe(job)
        try:
            while True:
                ev = await q.get()
                await ws.send_json(ev)
                if ev.get("type") in ("done", "error", "cancelled"):
                    break
        except WebSocketDisconnect:
            pass
        finally:
            jobs.unsubscribe(job, q)
            with contextlib.suppress(Exception):
                await ws.close()

    # ------------------------------------------------------------ devices
    @app.get("/v1/devices")
    def devices(_d: Auth) -> list[dict[str, Any]]:
        return [
            {"id": d.id, "name": d.name, "created_at": d.created_at, "last_seen": d.last_seen}
            for d in pairing.devices.values()
        ]

    @app.delete("/v1/devices/{device_id}")
    def revoke(device_id: str, _d: Auth) -> dict[str, Any]:
        return {"ok": pairing.revoke(device_id)}

    return app
