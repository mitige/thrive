#!/usr/bin/env bash
# One-change-at-a-time S3 ablation sweep: which part of the training loop degrades the policy?
#
# Every arm resumes the same start checkpoint with the same seed and config, trains 40 iterations
# (exact Slater reward set; reference arm "baseline" already measured in results/ENGINEERING_STATUS_2026-12-06.md),
# then plays its live i40 weights against the start: 128 x 120 s 2v2, deterministic elite profile.
# Arms run sequentially; an arm that dies (e.g. KS-2 from another GPU tenant) is retried from scratch.
# Results: results/sweeps/s3_ablation_20261206/summary.tsv (+ per-arm train/eval logs).
set -uo pipefail
ROOT=/home/yes/mech/thrive
cd "$ROOT"
START="${START:-checkpoints/anchor_s3_fp32_ab_i0040.thrv}"
OUT="$ROOT/results/sweeps/s3_ablation_20261206"
THR=/home/yes/.local/bin/thrive
HEADROOM_MIB="${HEADROOM_MIB:-4500}"
mkdir -p "$OUT"
# Base config as ordered key/value pairs; arms override individual keys (clap rejects repeated flags).
BASE_KEYS=(stage iterations n-arenas rollout-steps ppo-epochs minibatch-size lr k-rollout k-train ent-coef
           es-every es-perturb dusk-every eval-every eval-games eval-secs pbt-pop reward-set kl-lr-max)
declare -A BASE=(
  [stage]=S3 [iterations]=40 [n-arenas]=384 [rollout-steps]=64 [ppo-epochs]=2 [minibatch-size]=256
  [lr]=0.00012 [k-rollout]=2 [k-train]=2 [ent-coef]=0.005 [es-every]=24 [es-perturb]=8
  [dusk-every]=20 [eval-every]=40 [eval-games]=8 [eval-secs]=60 [pbt-pop]=16 [reward-set]=slater [kl-lr-max]=2.5
)
declare -A ARMS=(
  [dusk_off]="dusk-every=0"
  [es_off]="es-every=0"
  [dusk_es_off]="dusk-every=0 es-every=0"
  [small_lr]="lr=0.00004 kl-lr-max=1.0"
  [ent0]="ent-coef=0.0"
  [ep1]="ppo-epochs=1"
)
build_args() { # $1 = "k=v k=v"
  declare -A cfg
  for k in "${BASE_KEYS[@]}"; do cfg[$k]="${BASE[$k]}"; done
  for kv in $1; do cfg[${kv%%=*}]="${kv#*=}"; done
  ARGS=()
  for k in "${BASE_KEYS[@]}"; do ARGS+=("--$k" "${cfg[$k]}"); done
}
ORDER=(small_lr ent0 ep1 dusk_es_off es_off)
[ -f "$OUT/summary.tsv" ] || printf 'arm\toverrides\twin_rate\tW-D-L\tci95\tgoals\tckpt_sha256\tfinished\n' > "$OUT/summary.tsv"

wait_headroom() {
  while :; do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
    if pgrep -x thrive >/dev/null && pgrep -af 'release/thrive gpu-train' | grep -v sweep_s3 >/dev/null; then
      echo "$(date -Is) another gpu-train is running; waiting"
    elif [ "$used" -le "$HEADROOM_MIB" ]; then
      return 0
    else
      echo "$(date -Is) waiting for GPU headroom (used ${used} MiB)"
    fi
    sleep 30
  done
}

for arm in "${ORDER[@]}"; do
  if grep -q "^${arm}	" "$OUT/summary.tsv"; then
    echo "skip $arm (already in summary)"
    continue
  fi
  ov=${ARMS[$arm]}
  ck="$ROOT/checkpoints/runs/sweep_${arm}"
  ok=0
  for try in 1 2 3; do
    wait_headroom
    rm -f "$ck"/rolling_s3_i0040.thrv
    mkdir -p "$ck" "$OUT/$arm"
    build_args "$ov"
    echo "$(date -Is) [$arm] try $try: ${ARGS[*]}" | tee -a "$OUT/$arm/train.log"
    if [ -f "$OUT/$arm/train.log" ] && [ "$(stat -c%s "$OUT/$arm/train.log" 2>/dev/null || echo 0)" -ge $((8 * 1024 * 1024)) ]; then
      mv -f "$OUT/$arm/train.log" "$OUT/$arm/train.log.1"
    fi
    THRIVE_CORPUS_ROOT="${THRIVE_CORPUS_ROOT:-/home/yes/mech}" THRIVE_CHECKPOINTS_DIR="$ck" THRIVE_RESULTS_DIR="$OUT/$arm" "$THR" gpu-train --resume "$START" \
      --out-ckpt "$ck/stage_final.thrv" "${ARGS[@]}" >>"$OUT/$arm/train.log" 2>&1
    rc=$?
    echo "$(date -Is) [$arm] exit $rc" | tee -a "$OUT/$arm/train.log"
    if [ "$rc" -eq 0 ] && [ -f "$ck/rolling_s3_i0040.thrv" ]; then ok=1; break; fi
    sleep 60
  done
  if [ "$ok" -ne 1 ]; then
    printf '%s\t%s\tFAILED\t-\t-\t-\t-\t%s\n' "$arm" "$ov" "$(date -Is)" >> "$OUT/summary.tsv"
    continue
  fi
  sha="$(sha256sum "$ck/rolling_s3_i0040.thrv" | cut -c1-16)"
  wait_headroom
  THRIVE_RESULTS_DIR="$OUT/$arm" THRIVE_CHECKPOINTS_DIR=/tmp/thrive-sweep-evalck "$THR" eval-vs \
    --checkpoint "$ck/rolling_s3_i0040.thrv" --opponent-ckpt "$START" --games 128 --secs 120 --seed 43794 \
    > "$OUT/$arm/eval_vs_start.log" 2>&1
  line="$(grep -E '^  vs ' "$OUT/$arm/eval_vs_start.log" | tail -1)"
  wr="$(echo "$line" | sed -E 's/.*:\s+([0-9.]+)% \(([0-9]+W-[0-9]+D-[0-9]+L), goals ([0-9]+:[0-9]+), 95%CI \[([^]]+)\].*/\1\t\2\t[\4]\t\3/')"
  printf '%s\t%s\t%s\t%s\t%s\n' "$arm" "$ov" "$wr" "$sha" "$(date -Is)" >> "$OUT/summary.tsv"
  echo "$(date -Is) [$arm] $line"
done
echo "$(date -Is) sweep complete"
