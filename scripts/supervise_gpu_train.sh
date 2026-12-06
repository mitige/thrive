#!/usr/bin/env bash
# Crash-resumable supervisor for `thrive gpu-train`.
#
# Usage: scripts/supervise_gpu_train.sh <run_tag> <initial_resume.thrv> [gpu-train args without --resume/--out-ckpt]
#
# - Every run writes its rolling checkpoints into its own directory checkpoints/runs/<run_tag>/
#   (THRIVE_CHECKPOINTS_DIR), so rolling_<stage>_iNNNN names never collide with other runs.
# - On a non-zero exit (e.g. KS-2 VRAM_HARD_CAP tripped because another GPU tenant loaded a model)
#   it waits for GPU headroom and resumes from the newest rolling checkpoint of THIS run, falling
#   back to the previous resume point if none was written. The kill-switch itself is never relaxed.
# - Refuses to start while another `thrive gpu-train` process is alive.
set -uo pipefail

TAG="${1:?run tag}"
INIT="${2:?initial resume checkpoint}"
shift 2
ROOT=/home/yes/mech/thrive
BIN="${THRIVE_BIN:-$ROOT/target/release/thrive}"
RUN_DIR="$ROOT/checkpoints/runs/$TAG"
LOG="/tmp/thrive-bench/${TAG}.log"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-40}"
HEADROOM_MIB="${HEADROOM_MIB:-4500}"   # start only when total device VRAM used <= this

mkdir -p "$RUN_DIR" /tmp/thrive-bench
cd "$ROOT"
export THRIVE_REQUIRE_CUDA=1
export THRIVE_CORPUS_ROOT="${THRIVE_CORPUS_ROOT:-/home/yes/mech}"
export THRIVE_CHECKPOINTS_DIR="$RUN_DIR"

rotate_log() {
  local f="$1" max=$((8 * 1024 * 1024))
  if [ -f "$f" ] && [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -ge "$max" ]; then
    mv -f "$f" "${f}.1"
  fi
}

cur="$INIT"
for attempt in $(seq 1 "$MAX_ATTEMPTS"); do
  rotate_log "$LOG"
  while :; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
    if pgrep -f "^$BIN gpu-train" >/dev/null || pgrep -f '/target/release/thrive gpu-train' >/dev/null; then
      echo "$(date -Is) [$TAG] another thrive gpu-train is running; waiting" | tee -a "$LOG"
    elif [ "$used" -le "$HEADROOM_MIB" ]; then
      break
    else
      echo "$(date -Is) [$TAG] waiting for GPU headroom (used ${used} MiB > ${HEADROOM_MIB})" | tee -a "$LOG"
    fi
    sleep 30
  done
  echo "$(date -Is) [$TAG] attempt ${attempt}/${MAX_ATTEMPTS}: resume=$cur sha256=$(sha256sum "$cur" | cut -c1-16)" | tee -a "$LOG"
  start_epoch="$(date +%s)"
  "$BIN" gpu-train --resume "$cur" --out-ckpt "$RUN_DIR/stage_final.thrv" "$@" >>"$LOG" 2>&1
  rc=$?
  echo "$(date -Is) [$TAG] gpu-train exited rc=$rc" | tee -a "$LOG"
  if [ "$rc" -eq 0 ]; then
    exit 0
  fi
  newest="$(find "$RUN_DIR" -maxdepth 1 -name 'rolling_*.thrv' -newermt "@$start_epoch" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)"
  if [ -n "$newest" ]; then
    cur="$newest"
  fi
  sleep 60
done
echo "$(date -Is) [$TAG] giving up after $MAX_ATTEMPTS attempts" | tee -a "$LOG"
exit 1
