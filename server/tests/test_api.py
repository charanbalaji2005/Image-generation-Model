"""HTTP + WebSocket API tests (pairing, auth, uploads, jobs, real progress events)."""

from __future__ import annotations

import io
import json
import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from image_engine.api.app import create_app
from image_engine.api.auth import PairingManager


@pytest.fixture(scope="module")
def client(engine) -> Iterator[tuple[TestClient, PairingManager]]:
    pairing = PairingManager(engine.settings.state_dir / "api-test", code_ttl_s=600)
    app = create_app(engine, pairing)
    with TestClient(app) as c:
        yield c, pairing


@pytest.fixture(scope="module")
def auth(client) -> dict[str, str]:
    c, pairing = client
    r = c.post("/v1/pair", json={"code": pairing.current_code(), "device_name": "pytest"})
    assert r.status_code == 200
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _png(color=(10, 200, 30), size=(256, 256)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _wait(c: TestClient, job_id: str, headers: dict[str, str], timeout: float = 300) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"/v1/jobs/{job_id}", headers=headers).json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.2)
    raise TimeoutError(job_id)


def test_health_is_public_and_everything_else_requires_pairing(client) -> None:
    c, _ = client
    assert c.get("/v1/health").json()["ok"] is True
    assert c.get("/v1/models").status_code == 401
    assert c.get("/v1/models", headers={"Authorization": "Bearer nope"}).status_code == 401


def test_pairing_rejects_wrong_code_and_rate_limits(engine) -> None:
    pairing = PairingManager(engine.settings.state_dir / "rl-test")
    app = create_app(engine, pairing)
    with TestClient(app) as c:
        wrong = "000000" if pairing.current_code() != "000000" else "111111"
        codes = [c.post("/v1/pair", json={"code": wrong}).status_code for _ in range(6)]
        assert codes[:5] == [403] * 5 and codes[5] == 429


def test_models_system_and_instruction_endpoints(client, auth) -> None:
    c, _ = client
    models = c.get("/v1/models", headers=auth).json()
    assert [m["key"] for m in models] == ["sd15", "sana", "pixart", "wurstchen"]
    assert models[0]["installed"] is True and models[1]["installed"] is False
    assert "masked" in models[0]["capabilities"]
    sysinfo = c.get("/v1/system", headers=auth).json()
    assert sysinfo["device"] == "cpu"
    plan = c.post(
        "/v1/instructions/parse", json={"instruction": "Make the shirt black", "has_mask": True}, headers=auth
    ).json()
    assert plan["op"] == "recolor" and plan["supported"]


def test_generate_job_streams_real_progress(client, auth) -> None:
    c, _pairing = client
    r = c.post("/v1/generate", json={"prompt": "a red cat", "steps": 3, "seed": 1, "mode": "fast"}, headers=auth)
    job_id = r.json()["job_id"]
    token = auth["Authorization"].split()[1]
    events = []
    with c.websocket_connect(f"/v1/jobs/{job_id}/events?token={token}") as ws:
        while True:
            ev = ws.receive_json()
            events.append(ev)
            if ev["type"] in ("done", "error", "cancelled"):
                break
    types = [e["type"] for e in events]
    assert types[-1] == "done", events[-1]
    steps = [e for e in events if e["type"] == "step"]
    assert steps and steps[-1]["step"] == steps[-1]["total"]
    result = events[-1]["result"]
    iid = result["images"][0]["id"]
    img = c.get(f"/v1/images/{iid}", headers=auth)
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    meta = c.get(f"/v1/images/{iid}/meta", headers=auth).json()
    assert meta["model"] == "sd15" and meta["seed"] == 1
    assert c.post("/v1/feedback", json={"image_id": iid, "favourite": True}, headers=auth).json()["ok"]


def test_websocket_rejects_bad_token(client, auth) -> None:
    c, _ = client
    job_id = c.post("/v1/generate", json={"prompt": "x", "steps": 1, "mode": "fast"}, headers=auth).json()["job_id"]
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect), c.websocket_connect(f"/v1/jobs/{job_id}/events?token=bad") as ws:
        ws.receive_json()
    _wait(c, job_id, auth)


def test_upload_edit_with_mask_and_cancel(client, auth) -> None:
    c, _ = client
    up = c.post("/v1/images", files={"file": ("a.png", _png(), "image/png")}, headers=auth).json()
    mask = io.BytesIO()
    m = Image.new("L", (256, 256), 0)
    m.paste(255, (64, 64, 128, 128))
    m.save(mask, "PNG")
    req = {"image_id": up["id"], "instruction": "make the selected area blue", "steps": 3}
    r = c.post(
        "/v1/edit",
        data={"request": json.dumps(req)},
        files={"mask": ("m.png", mask.getvalue(), "image/png")},
        headers=auth,
    )
    j = _wait(c, r.json()["job_id"], auth)
    assert j["status"] in ("done", "error")
    if j["status"] == "error":  # "selected area" is vague: must be a clear message, not a crash
        assert j["error"]["code"] in ("invalid_request", "unsupported_operation")
    r2 = c.post(
        "/v1/edit", data={"request": json.dumps({"image_id": up["id"], "instruction": "make it warmer"})}, headers=auth
    )
    assert _wait(c, r2.json()["job_id"], auth)["status"] == "done"
    long_job = c.post("/v1/generate", json={"prompt": "a dog", "steps": 60, "mode": "fast"}, headers=auth)
    jid = long_job.json()["job_id"]
    time.sleep(1.0)
    assert c.post(f"/v1/jobs/{jid}/cancel", headers=auth).json()["ok"] is True
    assert _wait(c, jid, auth)["status"] == "cancelled"


def test_invalid_requests(client, auth) -> None:
    c, _ = client
    assert c.post("/v1/generate", json={"prompt": ""}, headers=auth).status_code == 422
    assert c.post("/v1/generate", json={"prompt": "x", "aspect_ratio": "wide"}, headers=auth).status_code == 422
    assert c.get("/v1/images/../../etc", headers=auth).status_code in (400, 404)
    assert (
        c.post("/v1/images", files={"file": ("a.png", b"not an image", "image/png")}, headers=auth).status_code == 400
    )
    r = c.post("/v1/adapters", data={"name": "bad"}, files={"file": ("x.safetensors", b"\x00" * 16)}, headers=auth)
    assert r.status_code == 422


def test_cors_allows_localhost_only(client) -> None:
    c, _ = client
    ok = c.options(
        "/v1/health",
        headers={"Origin": "http://localhost:51234", "Access-Control-Request-Method": "GET"},
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:51234"
    denied = c.options(
        "/v1/health",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in denied.headers
