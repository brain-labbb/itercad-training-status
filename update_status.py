#!/usr/bin/env python3
"""探测 ppu7 上 IterCAD 训练状态 -> data.json -> git push（GitHub Pages 自动重建）。

用法: python3 update_status.py
只读探测：nvidia-smi / logging.jsonl / curl 健康检查 / 进程与磁盘。不改远端任何状态。
"""
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent
TZ = timezone(timedelta(hours=8))  # Asia/Shanghai
HOST = "ppu7"

# 在 ppu7 上以 `python3 -` 从 stdin 执行（远端 cmdline 不含脚本内容，避免 pgrep 自匹配）
COLLECTOR = r'''
import json, os, re, subprocess, time
from pathlib import Path

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""

out = {"host_time": time.time()}

gpus = []
for line in sh("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits").splitlines():
    try:
        i, mu, mt, u = [x.strip() for x in line.split(",")]
        gpus.append({"i": int(i), "mem": int(mu), "total": int(mt), "util": int(u)})
    except Exception:
        pass
out["gpus"] = gpus

svc = {}
for port, role in ((8000, "IterCAD-RL 推理"), (8001, "Qwen3.5-4B-base 推理"), (8099, "训练监控面板")):
    url = f"http://127.0.0.1:{port}/" + ("" if port == 8099 else "v1/models")
    code = sh("curl -s -m 5 -o /dev/null -w %{http_code} " + url)
    svc[str(port)] = {"http": int(code) if code.isdigit() else 0, "role": role}
out["services"] = svc

procs = []
for p in Path("/proc").glob("[0-9]*/cmdline"):
    try:
        argv = [a.decode(errors="replace") for a in p.read_bytes().split(b"\0") if a]
        if not argv:
            continue
        if any(a in ("swift.cli.sft", "swift.cli.rlhf") or a.endswith(("/swift/cli/sft.py", "/swift/cli/rlhf.py")) for a in argv):
            pid = p.parent.name
            procs.append({"pid": int(pid), "start": os.stat("/proc/" + pid).st_mtime,
                          "cmd": " ".join(argv)[:160]})
    except Exception:
        pass
out["procs"] = procs
out["training_running"] = bool(procs)

runs = []
for root, pat in (("/workspace/lyb_ppu/sft_probe", "out*/**/logging.jsonl"),
                  ("/workspace/lyb_ppu/rl_probe", "out*/**/logging.jsonl"),
                  ("/mnt/data/lyb/output", "**/logging.jsonl")):
    rp = Path(root)
    if not rp.exists():
        continue
    for lj in sorted(rp.glob(pat)):
        rd = lj.parent
        pts, finished, total = [], False, None
        try:
            for line in lj.read_text().splitlines():
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if "train_runtime" in d:
                    finished = True
                if "loss" not in d:
                    continue
                gs = str(d.get("global_step/max_steps", ""))
                if "/" not in gs:
                    continue
                try:
                    step = int(gs.split("/")[0]); total = int(gs.split("/")[1])
                except Exception:
                    continue
                def num(k):
                    v = d.get(k)
                    try:
                        return float(v)
                    except Exception:
                        return None
                pts.append({"step": step, "loss": num("loss"), "grad_norm": num("grad_norm"),
                            "token_acc": num("token_acc"), "lr": num("learning_rate"),
                            "epoch": num("epoch"), "mem": num("memory(GiB)"),
                            "speed": num("train_speed(s/it)"),
                            "reward": num("reward"), "reward_std": num("reward_std"),
                            "num_turns": num("num_turns"), "gvpm_mask": num("gvpm/mask_ratio"),
                            "r_chamfer": num("rewards/CADChamferReward/mean"),
                            "r_format": num("rewards/CADFormatReward/mean"),
                            "r_progress": num("rewards/CADProgressReward/mean"),
                            "r_cdvalue": num("rewards/CADCDValueReward/mean"),
                            "r_invalid": num("rewards/CADInvalidReward/mean"),
                            "comp_len": num("completions/mean_length")})
        except Exception:
            continue
        if not pts:
            continue
        if len(pts) > 3000:
            pts = pts[-3000:]
        model = ds = ""
        try:
            a = json.loads((rd / "args.json").read_text())
            model = str(a.get("model", ""))
            dsp = a.get("deepspeed")
            ds = (dsp.get("zero_optimization", {}).get("stage") if isinstance(dsp, dict) else dsp) or ""
            ds = f"zero{ds}" if str(ds).isdigit() else str(ds)
        except Exception:
            pass
        started = None
        mm = re.search(r"v\d+-(\d{8})-(\d{6})", rd.name)
        if mm:
            try:
                started = time.mktime(time.strptime(mm.group(1) + mm.group(2), "%Y%m%d%H%M%S"))
            except Exception:
                pass
        cps = sorted([c.name for c in rd.glob("checkpoint-*") if c.is_dir()],
                     key=lambda s: int(re.sub(r"\D", "", s) or 0))
        name = str(rd.relative_to(rp))
        runs.append({"name": name, "path": str(rd), "points": pts, "latest": pts[-1],
                     "total_steps": total, "finished": finished, "model": model,
                     "deepspeed": ds, "started": started, "checkpoints": cps,
                     "phase": "rl" if ("rl_probe" in str(rd) or "IterCAD-RL" in str(rd)) else "sft"})
out["runs"] = runs

# continuous eval results (eval_watch watcher)
ev = []
try:
    for line in Path("/workspace/lyb_ppu/eval_watch/results.jsonl").read_text().splitlines():
        try: ev.append(json.loads(line))
        except Exception: pass
except Exception: pass
out["eval_results"] = ev

ref = {}
try: ref = json.loads(Path("/workspace/lyb_ppu/eval_watch/reference.json").read_text())
except Exception: pass
out["eval_reference"] = ref
if runs and procs:
    newest = max(runs, key=lambda r: r.get("started") or 0)
    newest["active"] = True

try:
    st = os.statvfs("/workspace")
    out["disk_free_gb"] = round(st.f_bavail * st.f_frsize / 1e9, 1)
except Exception:
    pass

print(json.dumps(out, ensure_ascii=False))
'''


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


def main():
    now = datetime.now(TZ)
    stamp = now.isoformat(timespec="seconds")
    prev = {}
    try:
        prev = json.loads((REPO / "data.json").read_text())
    except Exception:
        pass
    try:
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", HOST,
             "source /workspace/lyb_ppu/ppu_env7.sh >/dev/null 2>&1; python3 -"],
            input=COLLECTOR, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout)[-400:])
        remote = json.loads(r.stdout)
        data = {"updated_at": stamp, "ssh_ok": True, **remote}
    except Exception as e:
        data = dict(prev)
        data.update({"updated_at": stamp, "ssh_ok": False, "error": str(e)[:300]})

    (REPO / "data.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))

    runs = data.get("runs") or []
    latest = runs[-1]["latest"] if runs else {}
    gpus = data.get("gpus") or []
    free = sum(1 for g in gpus if g["util"] < 10 and g["mem"] < 2000)
    svc = data.get("services") or {}
    svc_ok = sum(1 for p in ("8000", "8001") if svc.get(p, {}).get("http") == 200)
    summary = (f"ssh={'OK' if data.get('ssh_ok') else 'FAIL'} "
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
    print(f"[{stamp}] {summary} git={pushed}")
    if not data.get("ssh_ok"):
        print("SSH_ERROR:", data.get("error", ""))
    for run in runs:
        print(f"RUN {run['name']}: steps={run['latest'].get('step')}/{run.get('total_steps')} "
              f"loss={run['latest'].get('loss')} finished={run.get('finished')} "
              f"active={run.get('active', False)} checkpoints={run.get('checkpoints')}")


if __name__ == "__main__":
    main()
