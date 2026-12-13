"""Device pairing and bearer-token authentication for the local server.

The server shows a 6-digit pairing code in its console. A device that submits
the code receives a random 256-bit token; only its SHA-256 is stored. Failed
attempts are rate limited so the code cannot be brute-forced.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass
class Device:
    id: str
    name: str
    token_sha256: str
    created_at: str
    last_seen: str


class PairingManager:
    MAX_FAILURES = 5
    WINDOW_S = 60.0

    def __init__(self, state_dir: Path, code_ttl_s: int = 600) -> None:
        self.path = state_dir / "devices.json"
        self.code_ttl_s = code_ttl_s
        self._lock = threading.Lock()
        self._failures: list[float] = []
        self.devices: dict[str, Device] = {}
        if self.path.exists():
            for d in json.loads(self.path.read_text(encoding="utf-8")):
                dev = Device(**d)
                self.devices[dev.id] = dev
        self.code = ""
        self.code_expires = 0.0
        self.rotate()

    def rotate(self) -> str:
        self.code = f"{secrets.randbelow(10**6):06d}"
        self.code_expires = time.time() + self.code_ttl_s
        return self.code

    def current_code(self) -> str:
        if time.time() > self.code_expires:
            self.rotate()
        return self.code

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(d) for d in self.devices.values()], indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def rate_limited(self) -> bool:
        now = time.time()
        self._failures = [t for t in self._failures if now - t < self.WINDOW_S]
        return len(self._failures) >= self.MAX_FAILURES

    def pair(self, code: str, name: str) -> tuple[Device, str] | None:
        with self._lock:
            if self.rate_limited():
                raise PermissionError("too many attempts; wait a minute")
            if time.time() > self.code_expires or not hmac.compare_digest(code.strip(), self.code):
                self._failures.append(time.time())
                return None
            token = secrets.token_urlsafe(32)
            now = datetime.now(UTC).isoformat()
            dev = Device(
                id=secrets.token_hex(8),
                name=name[:60] or "device",
                token_sha256=hashlib.sha256(token.encode()).hexdigest(),
                created_at=now,
                last_seen=now,
            )
            self.devices[dev.id] = dev
            self._save()
            self.rotate()
            return dev, token

    def verify(self, token: str | None) -> Device | None:
        if not token:
            return None
        h = hashlib.sha256(token.encode()).hexdigest()
        for dev in self.devices.values():
            if hmac.compare_digest(dev.token_sha256, h):
                dev.last_seen = datetime.now(UTC).isoformat()
                return dev
        return None

    def revoke(self, device_id: str) -> bool:
        with self._lock:
            if self.devices.pop(device_id, None) is None:
                return False
            self._save()
            return True
