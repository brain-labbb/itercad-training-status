#!/usr/bin/env bash
# ppu7 自治探测守护：每 600s 本机采集并推送 GitHub Pages。脱离 Codex/Mac。
# 启动: setsid nohup ./probe_daemon.sh >/dev/null 2>&1 &
# 停止: kill "$(cat probe.pid)"
source /workspace/lyb_ppu/ppu_env7.sh >/dev/null 2>&1
cd /workspace/lyb_ppu/status_page || exit 1
echo "$$" > probe.pid
echo "[daemon] started pid=$$ at $(date '+%F %T')" >> probe.log
while true; do
  python3 probe_local.py >> probe.log 2>&1
  sleep 600
done
