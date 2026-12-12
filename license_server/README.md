# License Server Rebuild

Minimal replacement backend for `ce_huang/app/cardkey.py` when original server is unavailable.

## Endpoints

- `POST /api/license/check`
- `POST /api/license/activate`
- `POST /api/admin/license/issue`

## Quick Start

```powershell
$env:LICENSE_ADMIN_PASSWORD="change-me-now"
$env:LICENSE_PORT="3000"
python .\license_server\server.py
```

Notes:
- Uses SQLite at `license_server/state.db` by default.
- Override with `LICENSE_DB_PATH`.

## Smoke Test

```powershell
python .\license_server\smoke_test.py
```

## Client Side Pointing

`ce_huang/app/cardkey.py` now supports environment override:

- `KAMI_URL` (default stays `http://111.229.112.157:3000`)

Example:

```powershell
$env:KAMI_URL="http://127.0.0.1:3000"
```

Then run your recovery tool:

```powershell
$env:KAMI_ADMIN_PASSWORD="change-me-now"
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\admin_reissue_and_recover.py"
```

