#!/usr/bin/env bash
cd /workspace/lyb_ppu/status_page || exit 1
if [ -f probe.pid ]; then
  PID=$(cat probe.pid)
  kill "$PID" 2>/dev/null && echo "stopped daemon pid=$PID" || echo "pid $PID not running"
  pkill -f "probe_local.py" 2>/dev/null
  rm -f probe.pid
else
  echo "no probe.pid"
fi
