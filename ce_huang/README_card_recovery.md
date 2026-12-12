# Card Recovery (Owner/Admin)

This directory includes two recovery helpers:

- `recover_card_record.py`: activate with an existing valid card.
- `admin_reissue_and_recover.py`: request/reissue a card from your backend, then activate locally.

## 1) Recover with known card

```powershell
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\recover_card_record.py" --card "KM-XXXX-XXXX-XXXX-XXXX"
```

## 2) Reissue from backend then recover

Set token (optional if backend is private network and does not require token):

```powershell
$env:KAMI_URL="http://127.0.0.1:3000"
$env:KAMI_ADMIN_TOKEN="YOUR_ADMIN_TOKEN"

# If backend returns 401 ADMIN_REQUIRED, set admin password:
$env:KAMI_ADMIN_PASSWORD="YOUR_ADMIN_PASSWORD"
```

Dry-run (verify request body only):

```powershell
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\admin_reissue_and_recover.py" --dry-run
```

Actual run:

```powershell
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\admin_reissue_and_recover.py"
```

Or pass password directly:

```powershell
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\admin_reissue_and_recover.py" --admin-password "YOUR_ADMIN_PASSWORD"
```

If your admin endpoint path differs:

```powershell
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\admin_reissue_and_recover.py" --endpoint "/api/your/admin/issue"
```

If your backend expects custom body fields:

```powershell
& "D:\workspace\maplestory-auto-ds\ce_huang\runtime\python.exe" "D:\workspace\maplestory-auto-ds\ce_huang\admin_reissue_and_recover.py" --body '{"softwareId":"{software_id}","deviceId":"{device_id}","days":{days},"plan":"{plan}"}'
```

## Expected success checks

- `%LOCALAPPDATA%\MapleShapeMonitor\card.json` exists.
- Startup log contains: `[card] 授权有效 ... 直接进入`.

