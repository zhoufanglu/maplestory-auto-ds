#!/usr/bin/env python3
"""Admin-side reissue helper + local recovery.

This script is for legitimate operators of the licensing backend.
It does NOT bypass licensing. It requests a card from an admin endpoint,
then calls cardkey.activate_card to generate local card.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


HERE = Path(__file__).resolve().parent
APP_DIR = HERE / "app"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Request/reissue a card from your backend and recover local card.json"
    )
    parser.add_argument("--base-url", default="http://111.229.112.157:3000", help="Backend base URL")
    parser.add_argument(
        "--endpoint",
        default="/api/admin/license/issue",
        help="Admin endpoint path for issuing/rebinding a card",
    )
    parser.add_argument(
        "--token",
        default="",
        help="Admin bearer token (or set env KAMI_ADMIN_TOKEN)",
    )
    parser.add_argument(
        "--admin-password",
        default="",
        help="Admin password (or set env KAMI_ADMIN_PASSWORD)",
    )
    parser.add_argument(
        "--body",
        default="",
        help=(
            "JSON body template. Supports placeholders: {software_id}, {device_id}, {days}, "
            "{plan}, {customer}."
        ),
    )
    parser.add_argument("--software-id", default="mxdcehuang", help="Software ID")
    parser.add_argument("--device-id", default="", help="Device id (default: auto detect)")
    parser.add_argument("--days", type=int, default=30, help="Days for issued card")
    parser.add_argument("--plan", default="manual-reissue", help="Plan name")
    parser.add_argument("--customer", default="self-owner", help="Customer label")
    parser.add_argument("--timeout", type=float, default=12.0, help="HTTP timeout seconds")
    parser.add_argument("--dry-run", action="store_true", help="Only print request body, do not call backend")
    parser.add_argument(
        "--no-activate",
        action="store_true",
        help="Do not run local activation after obtaining card from backend",
    )
    return parser


def _http_post(
    url: str,
    body: Dict[str, Any],
    token: str,
    admin_password: str,
    timeout: float,
) -> Dict[str, Any]:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Accept": "application/json",
        "User-Agent": "admin-reissue-helper/1.0",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if admin_password:
        # http.client headers are latin-1 encoded; avoid crashes on non-latin chars.
        try:
            admin_password.encode("latin-1")
            headers["X-Admin-Password"] = admin_password
        except UnicodeEncodeError:
            pass

    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read(262144).decode("utf-8", "replace")
            return {"status": resp.status, "json": json.loads(text) if text.strip() else {}}
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        payload = {}
        try:
            payload = json.loads(text) if text.strip() else {}
        except Exception:
            payload = {"raw": text}
        return {"status": exc.code, "json": payload}


def _lookup_path(obj: Any, path: str) -> Optional[Any]:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _extract_card(payload: Dict[str, Any]) -> Optional[str]:
    candidates: Iterable[str] = (
        "key",
        "card",
        "cardKey",
        "license.key",
        "license.card",
        "data.key",
        "data.card",
        "data.cardKey",
    )
    for key in candidates:
        value = _lookup_path(payload, key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _render_body_template(template: str, values: Dict[str, Any]) -> str:
    """Render placeholders without touching JSON braces.

    Supported placeholders: {software_id}, {device_id}, {days}, {plan}, {customer}
    """
    text = template
    for key, value in values.items():
        text = text.replace("{" + key + "}", str(value))
    return text


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    sys.path.insert(0, str(APP_DIR))
    try:
        import cardkey
    except Exception as exc:
        print(f"[error] Failed to import cardkey: {exc}")
        return 2

    device = args.device_id.strip() or cardkey.device_id(str(APP_DIR))
    token = args.token.strip() or os.environ.get("KAMI_ADMIN_TOKEN", "").strip()
    admin_password = (
        args.admin_password.strip() or os.environ.get("KAMI_ADMIN_PASSWORD", "").strip()
    )

    body_template = args.body.strip() or (
        '{"softwareId":"{software_id}","deviceId":"{device_id}",' \
        '"days":{days},"plan":"{plan}","customer":"{customer}"}'
    )
    body_text = _render_body_template(
        body_template,
        {
            "software_id": args.software_id,
            "device_id": device,
            "days": args.days,
            "plan": args.plan,
            "customer": args.customer,
        },
    )

    try:
        body = json.loads(body_text)
    except json.JSONDecodeError as exc:
        print(f"[error] Invalid body JSON: {exc}")
        print("[hint] Provide --body with valid JSON.")
        return 2

    # Some backends require password-based admin auth in request body.
    if admin_password and "adminPassword" not in body:
        body["adminPassword"] = admin_password

    url = args.base_url.rstrip("/") + "/" + args.endpoint.lstrip("/")

    print(f"[info] device_id={device}")
    print(f"[info] request_url={url}")
    print(f"[info] request_body={json.dumps(body, ensure_ascii=False)}")

    if args.dry_run:
        print("[ok] dry-run complete")
        return 0

    result = _http_post(url, body, token, admin_password, timeout=args.timeout)
    status = result["status"]
    payload = result["json"]
    print(f"[info] status={status}")
    print(f"[info] response={json.dumps(payload, ensure_ascii=False)}")

    if status < 200 or status >= 300:
        if status == 401:
            print(
                "[hint] Backend requires admin auth. Set --admin-password (or KAMI_ADMIN_PASSWORD)."
            )
        print("[error] Admin endpoint failed. Check token, endpoint, and payload.")
        return 1

    card = _extract_card(payload)
    if not card:
        print("[error] Could not find card key in response.")
        print("[hint] Adjust response mapping in _extract_card or return 'key'/'card' from backend.")
        return 1

    print(f"[ok] received card={card}")

    if args.no_activate:
        print("[ok] skip local activation (--no-activate)")
        return 0

    try:
        rec = cardkey.activate_card(card, device, root=str(HERE))
    except Exception as exc:
        print(f"[error] Local activation failed: {exc}")
        return 1

    ok, reason, info = cardkey.check_record(device, root=str(HERE))
    print(f"[check] ok={ok} reason={reason}")
    print(f"[check] expires_at={(info or {}).get('expires_at')}")
    print(f"[check] record_path={cardkey.record_path()}")
    print(f"[ok] activated card={rec.get('card')}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

