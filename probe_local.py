#!/usr/bin/env python3
"""ppu7 本机自治探测：本地采集 -> data.json -> git push（直连 GitHub，无需 Codex/Mac/SSH）。"""
import json, subprocess, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from update_status import COLLECTOR  # 复用采集逻辑，避免分叉

REPO = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))

def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)

def main():
    now = datetime.now(TZ); stamp = now.isoformat(timespec="seconds")
    try:
        r = subprocess.run([sys.executable, "-c", COLLECTOR], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout)[-400:])
        remote = json.loads(r.stdout)
        data = {"updated_at": stamp, "ssh_ok": True, "source": "ppu7-local", **remote}
    except Exception as e:
        prev = {}
        try:
            prev = json.loads((REPO / "data.json").read_text())
        except Exception:
            pass
        data = dict(prev); data.update({"updated_at": stamp, "ssh_ok": False, "error": str(e)[:300]})
    (REPO / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))

    runs = data.get("runs") or []
    latest = runs[-1]["latest"] if runs else {}
    gpus = data.get("gpus") or []
    free = sum(1 for g in gpus if g["util"] < 10 and g["mem"] < 2000)
    svc = data.get("services") or {}
    svc_ok = sum(1 for p in ("8000", "8001") if svc.get(p, {}).get("http") == 200)
    summary = (f"local={'OK' if data.get('ssh_ok') else 'FAIL'} "
               f"train={'RUNNING' if data.get('training_running') else 'idle'} "
               f"runs={len(runs)} step={latest.get('step', '-')} loss={latest.get('loss', '-')} "
               f"freeGPU={free}/{len(gpus)} svc={svc_ok}/2 disk={data.get('disk_free_gb', '?')}GB")
    git("add", "data.json")
    pushed = "no-change"
    if git("status", "--porcelain").stdout.strip():
        git("commit", "-m", f"probe {now:%m-%d %H:%M} | {summary}")
        p = git("push", "origin", "main")
        pushed = "pushed" if p.returncode == 0 else "PUSH_FAIL"
        if p.returncode != 0:
            print("PUSH_FAIL:", (p.stderr or "")[-300:])
    print(f"[{stamp}] {summary} git={pushed}", flush=True)

if __name__ == "__main__":
    main()
