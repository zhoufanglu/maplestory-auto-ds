#!/usr/bin/env python3
"""Tiny smoke test for license_server/server.py."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

from server import Handler


def post(url: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        return exc.code, json.loads(raw) if raw else {}


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["LICENSE_DB_PATH"] = os.path.join(tmp, "state.db")
        os.environ["LICENSE_ADMIN_PASSWORD"] = "admin123"

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        host, port = server.server_address
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        time.sleep(0.1)

        base = f"http://{host}:{port}"

        code, data = post(
            base + "/api/admin/license/issue",
            {
                "softwareId": "mxdcehuang",
                "deviceId": "PC-TEST12345678",
                "days": 7,
                "plan": "smoke",
                "adminPassword": "admin123",
            },
        )
        assert code == 200 and data.get("ok") is True, (code, data)
        key = data.get("key")
        assert key and key.startswith("KM-"), data

        code, data = post(
            base + "/api/license/check",
            {
                "key": key,
                "deviceId": "PC-TEST12345678",
                "softwareId": "mxdcehuang",
            },
        )
        assert code == 200 and data.get("valid") is True, (code, data)

        server.shutdown()
        server.server_close()

    print("smoke_test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

