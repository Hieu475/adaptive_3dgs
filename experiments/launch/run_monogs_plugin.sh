#!/usr/bin/env bash
# Full MonoGS (tracking + windowed BA) with our v3c mapper as plug-in rendering map (docs/a, A.0b / P5).
#
#   experiments/launch/run_monogs_plugin.sh room0 [room1 ...]
#
# Env: CONFIG (MonoGS config instead of configs/rgbd/replica/<scene>_half_local.yaml), IDLE_MIN (watchdog: kill the run if its log is silent this long, default 25),
#      A3DGS_MAX_GAUSSIANS (plug-in map cap, default 1e6), MONOGS_DIR, MONOGS_ENV (default monogs).
#
# Why the wrapper: MonoGS runs a frontend and a backend process that share CUDA tensors. When one of them dies (OOM)
# the other waits on its queue forever, and the orphan keeps its VRAM, so every later run OOMs too. Each run therefore
# gets its own process group; on exit, crash, Ctrl-C or watchdog timeout the whole group is killed, and a run refuses
# to start while a stale MonoGS process still holds the GPU. VRAM is sampled every minute into <scene>.vram.csv.
# MonoGS needs its own conda env (env `ai` lacks diff_gaussian_rasterization); the plug-in imports this repo from it.
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
MONOGS_DIR="${MONOGS_DIR:-$HOME/Documents/external/MonoGS}"
MONOGS_ENV="${MONOGS_ENV:-monogs}"
IDLE_MIN="${IDLE_MIN:-25}"
OUT="${OUT_DIR:-$REPO/results/baselines/monogs_plugin}"
mkdir -p "$OUT"
PY="$(conda run -n "$MONOGS_ENV" which python)"

stale_pids() { pgrep -f "python.*slam\.py" || true; }

run_scene() {
  local scene="$1"
  local log="$OUT/${scene}.log" vram="$OUT/${scene}.vram.csv"
  local cfg="${CONFIG:-configs/rgbd/replica/${scene}_half_local.yaml}"   # CONFIG: override (absolute path ok)
  ( cd "$MONOGS_DIR" && [ -f "$cfg" ] ) || { echo "[$scene] missing $cfg"; return 1; }
  if [ -n "$(stale_pids)" ]; then
    echo "[$scene] stale MonoGS processes hold the GPU: $(stale_pids | tr '\n' ' ') -- kill them first"; return 1
  fi
  echo "[$scene] start $(date '+%F %T'), log $log"
  echo "time,gpu_used_mb,gpu_total_mb" > "$vram"
  ( cd "$MONOGS_DIR" && MONOGS_A3DGS=1 MONOGS_A3DGS_REPO="$REPO" MONOGS_A3DGS_OUT="$OUT" PYTHONUNBUFFERED=1 \
      exec setsid "$PY" slam.py --config "$cfg" ) > "$log" 2>&1 &
  local pid=$!
  # setsid makes the child its own group leader: pgid == pid
  trap 'kill -TERM -- -'"$pid"' 2>/dev/null; sleep 5; kill -KILL -- -'"$pid"' 2>/dev/null; exit 130' INT TERM
  local status=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 60
    echo "$(date '+%T'),$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ' ')" >> "$vram"
    local idle=$(( ( $(date +%s) - $(stat -c %Y "$log") ) / 60 ))
    if [ "$idle" -ge "$IDLE_MIN" ]; then
      echo "[$scene] no log output for ${idle} min -> treating as hung, killing group $pid" | tee -a "$log"
      status=2; break
    fi
  done
  wait "$pid" 2>/dev/null; [ $status -eq 0 ] && status=$?
  # kill whatever is left of the group (orphaned backend holding VRAM)
  kill -TERM -- -"$pid" 2>/dev/null; sleep 5; kill -KILL -- -"$pid" 2>/dev/null
  trap - INT TERM
  if grep -q "A3DGS_PLUGIN " "$log"; then echo "[$scene] plug-in result: $OUT/${scene}.json"; fi
  if grep -qE "CUDA out of memory|OutOfMemoryError" "$log"; then echo "[$scene] CUDA OOM in log"; [ $status -eq 0 ] && status=3; fi
  [ -f "$OUT/${scene}.json" ] || { echo "[$scene] no plug-in result written"; [ $status -eq 0 ] && status=4; }
  echo "[$scene] end $(date '+%F %T'), status $status"
  return $status
}

for s in "$@"; do run_scene "$s"; done
