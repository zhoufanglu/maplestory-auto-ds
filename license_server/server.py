#!/usr/bin/env python3
"""Minimal license server compatible with ce_huang/app/cardkey.py.

Endpoints:
- POST /api/license/check
- POST /api/license/activate
- POST /api/admin/license/issue

No third-party dependencies. Uses sqlite3 from stdlib.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


DB_PATH = Path(os.environ.get("LICENSE_DB_PATH", "license_server/state.db")).resolve()
HOST = os.environ.get("LICENSE_HOST", "0.0.0.0")
PORT = int(os.environ.get("LICENSE_PORT", "3000"))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def parse_iso(value: str) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def km_key() -> str:
    body = secrets.token_hex(8).upper()  # 16 chars
    return "KM-" + "-".join(body[i : i + 4] for i in range(0, len(body), 4))


def ensure_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS licenses (
            id TEXT PRIMARY KEY,
            key TEXT UNIQUE NOT NULL,
            software_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',
            bound_device_id TEXT,
            expires_at TEXT NOT NULL,
            days INTEGER NOT NULL,
            plan TEXT,
            plan_name TEXT,
            customer TEXT,
            created_at TEXT NOT NULL,
            activated_at TEXT
        )
        """
    )
    conn.commit()


def db_connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    ensure_db(conn)
    return conn


def get_meta(conn: sqlite3.Connection, key: str) -> Optional[str]:
    row = conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )
    conn.commit()


def license_payload(row: sqlite3.Row) -> Dict[str, Any]:
    exp = row["expires_at"]
    exp_dt = parse_iso(exp)
    hours = 0
    if exp_dt is not None:
        hours = max(0, int((exp_dt - utc_now()).total_seconds() // 3600))
    return {
        "id": row["id"],
        "status": row["status"],
        "expiresAt": exp,
        "plan": row["plan"] or "manual",
        "planName": row["plan_name"] or row["plan"] or "manual",
        "days": int(row["days"]),
        "hours": hours,
        "activatedAt": row["activated_at"],
    }


def admin_ok(conn: sqlite3.Connection, headers: Dict[str, str], body: Dict[str, Any]) -> bool:
    configured = get_meta(conn, "admin_password_sha256")
    if not configured:
        # bootstrap from env on first start
        env_pw = os.environ.get("LICENSE_ADMIN_PASSWORD", "")
        if env_pw:
            configured = hash_password(env_pw)
            set_meta(conn, "admin_password_sha256", configured)
        else:
            return False

    header_pw = headers.get("x-admin-password", "")
    body_pw = str(body.get("adminPassword") or "")
    supplied = header_pw or body_pw
    if supplied and hash_password(supplied) == configured:
        return True

    # optional bearer token support
    bearer = headers.get("authorization", "")
    if bearer.lower().startswith("bearer "):
        token = bearer.split(" ", 1)[1].strip()
        stored = get_meta(conn, "admin_token")
        if stored and token == stored:
            return True

    return False


def find_license(conn: sqlite3.Connection, key: str, software_id: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM licenses WHERE key=? AND software_id=?",
        (key, software_id),
    ).fetchone()


def check_logic(row: sqlite3.Row, device_id: str) -> Tuple[int, Dict[str, Any]]:
    if row["status"] == "disabled":
        return HTTPStatus.FORBIDDEN, {"valid": False, "message": "该卡密已被停用", "license": license_payload(row)}

    exp = parse_iso(row["expires_at"])
    if exp is None or exp <= utc_now():
        return HTTPStatus.FORBIDDEN, {"valid": False, "message": "卡密已过期", "license": license_payload(row)}

    bound = row["bound_device_id"]
    if not bound:
        return HTTPStatus.CONFLICT, {
            "valid": False,
            "message": "卡密尚未激活",
            "license": license_payload(row),
        }

    if bound != device_id:
        return HTTPStatus.CONFLICT, {
            "valid": False,
            "message": "卡密已绑定其它设备",
            "license": license_payload(row),
        }

    return HTTPStatus.OK, {"valid": True, "message": "授权有效", "license": license_payload(row)}


@dataclass
class RequestCtx:
    conn: sqlite3.Connection
    headers_lower: Dict[str, str]


class Handler(BaseHTTPRequestHandler):
    server_version = "LicenseServer/1.0"

    def _json(self, code: int, payload: Dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except Exception:
            return {}

    def _ctx(self) -> RequestCtx:
        headers_lower = {k.lower(): v for k, v in self.headers.items()}
        return RequestCtx(conn=db_connect(), headers_lower=headers_lower)

    def do_POST(self) -> None:
        body = self._read_json()
        ctx = self._ctx()
        conn = ctx.conn
        try:
            if self.path == "/api/license/check":
                return self._handle_check(conn, body)
            if self.path == "/api/license/activate":
                return self._handle_activate(conn, body)
            if self.path == "/api/admin/license/issue":
                return self._handle_admin_issue(conn, ctx.headers_lower, body)
            return self._json(HTTPStatus.NOT_FOUND, {"ok": False, "message": "not found"})
        finally:
            conn.close()

    def _handle_check(self, conn: sqlite3.Connection, body: Dict[str, Any]) -> None:
        key = str(body.get("key") or "").strip()
        device_id = str(body.get("deviceId") or "").strip()
        software_id = str(body.get("softwareId") or "").strip()

        if not key or not device_id or not software_id:
            return self._json(HTTPStatus.BAD_REQUEST, {"valid": False, "message": "参数缺失"})

        row = find_license(conn, key, software_id)
        if not row:
            return self._json(HTTPStatus.NOT_FOUND, {"valid": False, "message": "卡密不存在（已被删除）"})

        code, payload = check_logic(row, device_id)
        return self._json(code, payload)

    def _handle_activate(self, conn: sqlite3.Connection, body: Dict[str, Any]) -> None:
        key = str(body.get("key") or "").strip()
        device_id = str(body.get("deviceId") or "").strip()
        software_id = str(body.get("softwareId") or "").strip()

        if not key or not device_id or not software_id:
            return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "message": "参数缺失"})

        row = find_license(conn, key, software_id)
        if not row:
            return self._json(HTTPStatus.NOT_FOUND, {"ok": False, "message": "卡密不存在（已被删除）"})

        if row["status"] == "disabled":
            return self._json(HTTPStatus.FORBIDDEN, {"ok": False, "message": "该卡密已被停用", "license": license_payload(row)})

        exp = parse_iso(row["expires_at"])
        if exp is None or exp <= utc_now():
            return self._json(HTTPStatus.FORBIDDEN, {"ok": False, "message": "卡密已过期", "license": license_payload(row)})

        bound = row["bound_device_id"]
        if bound and bound != device_id:
            return self._json(HTTPStatus.CONFLICT, {"ok": False, "message": "卡密已绑定其它设备", "license": license_payload(row)})

        if not bound:
            conn.execute(
                "UPDATE licenses SET bound_device_id=?, activated_at=? WHERE id=?",
                (device_id, to_iso(utc_now()), row["id"]),
            )
            conn.commit()
            row = find_license(conn, key, software_id)

        return self._json(
            HTTPStatus.OK,
            {"ok": True, "message": "激活成功", "license": license_payload(row)},
        )

    def _handle_admin_issue(
        self,
        conn: sqlite3.Connection,
        headers: Dict[str, str],
        body: Dict[str, Any],
    ) -> None:
        if not admin_ok(conn, headers, body):
            return self._json(
                HTTPStatus.UNAUTHORIZED,
                {"ok": False, "code": "ADMIN_REQUIRED", "message": "请输入正确的后台密码"},
            )

        software_id = str(body.get("softwareId") or "").strip()
        device_id = str(body.get("deviceId") or "").strip()
        days = int(body.get("days") or 30)
        plan = str(body.get("plan") or "manual-reissue")
        customer = str(body.get("customer") or "")

        if not software_id:
            return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "message": "softwareId 必填"})

        now = utc_now()
        expires = now + timedelta(days=max(1, days))
        key = km_key()
        lid = str(uuid.uuid4())

        conn.execute(
            """
            INSERT INTO licenses(id, key, software_id, status, bound_device_id, expires_at, days, plan, plan_name, customer, created_at, activated_at)
            VALUES(?, ?, ?, 'active', ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                lid,
                key,
                software_id,
                device_id or None,
                to_iso(expires),
                max(1, days),
                plan,
                plan,
                customer,
                to_iso(now),
                to_iso(now) if device_id else None,
            ),
        )
        conn.commit()

        row = find_license(conn, key, software_id)
        return self._json(
            HTTPStatus.OK,
            {
                "ok": True,
                "message": "发卡成功",
                "key": key,
                "license": license_payload(row),
            },
        )


def main() -> int:
    print(f"[license-server] db={DB_PATH}")
    print(f"[license-server] listen=http://{HOST}:{PORT}")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

