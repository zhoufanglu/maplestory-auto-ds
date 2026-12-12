#!/usr/bin/env python3
"""Recover local card record by running the official activation flow.

This script does NOT bypass licensing. It only calls the existing cardkey
module to activate a valid card and write %LOCALAPPDATA%/MapleShapeMonitor/card.json.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
APP_DIR = HERE / "app"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Activate a valid card and regenerate local card.json using the built-in "
            "cardkey module."
        )
    )
    parser.add_argument(
        "--card",
        default="",
        help="Card key (KM-XXXX-XXXX-XXXX-XXXX). If omitted, prompt securely.",
    )
    parser.add_argument(
        "--device-id",
        default="",
        help="Override device id (normally auto-detected).",
    )
    return parser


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
    card = args.card.strip()
    if not card:
        card = getpass.getpass("Enter card key: ").strip()

    if not card:
        print("[error] Empty card key.")
        return 1

    print(f"[info] device_id={device}")
    print(f"[info] app_dir={APP_DIR}")
    print(f"[info] local_record={cardkey.record_path()}")

    try:
        rec = cardkey.activate_card(card, device, root=str(HERE))
    except Exception as exc:
        print(f"[error] Activation failed: {exc}")
        return 1

    print("[ok] Activation succeeded.")
    print(f"[ok] card={rec.get('card')}")
    print(f"[ok] expires_at={rec.get('expires_at')}")

    ok, reason, info = cardkey.check_record(device, root=str(HERE))
    print(f"[check] ok={ok} reason={reason}")
    if info:
        print(f"[check] expires_at={info.get('expires_at')}")

    record_path = cardkey.record_path()
    if os.path.exists(record_path):
        print(f"[ok] card.json written: {record_path}")
    else:
        print(f"[warn] card.json not found after activation: {record_path}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

