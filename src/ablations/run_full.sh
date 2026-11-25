#!/usr/bin/env bash
# Full ablation batch: swapped, newline-only and rephrased on both models across 3 seeds, plus a control
# (real instructions, 1 seed) measuring how often a partner's goal gets met by accident.
# Settings match src/run_baseline.sh. Finished jobs are skipped, so rerunning resumes the batch.
# Usage: run_full.sh [jobs_at_once]
set -uo pipefail
PARALLEL="${1:-3}"
source /workspace/adam-vla-libero/setup/env.sh
# The pod's CPU quota is 27 cores but libraries see 256 and spawn a thread per core, which gets the jobs throttled.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd /workspace/adam-vla-libero
export ROOT=/workspace/outputs/ablations
export LOGS=/workspace/logs/ablations
export LORA=/workspace/adam-vla-libero/checkpoints/lora-goal10-40k-step40000
export REFERENCE=HuggingFaceVLA/smolvla_libero
mkdir -p "$ROOT" "$LOGS"
rm -f "$LOGS/FAILED"

run_job() {
  local model="$1" condition="$2" seed="$3"
  local name="$model-$condition-seed$seed" out="$ROOT/$model/$condition/seed_$seed" policy="$LORA"
  local rename=('--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}')
  if [ "$model" = reference ]; then policy="$REFERENCE"; rename=(); fi
  [ -f "$out/eval_info.json" ] && { echo "skip $name"; return 0; }
  rm -rf "$out"
  echo "start $name $(date -u +%T)"
  python src/ablations/instruction_override.py \
    --instructions="configs/instructions/$condition.json" \
    --policy.path="$policy" --policy.device=cuda --policy.n_action_steps=10 \
    --env.type=libero --env.task=libero_goal '--env.task_ids=[0,1,2,5,6,7]' \
    --env.observation_height=256 --env.observation_width=256 \
    --eval.batch_size=10 --eval.n_episodes=50 --seed="$seed" \
    --output_dir="$out" "${rename[@]}" > "$LOGS/$name.log" 2>&1
  local status=$?
  echo "end $name exit $status $(date -u +%T)"
  [ "$status" -eq 0 ] || echo "$name" >> "$LOGS/FAILED"
}
export -f run_job

{
  for condition in swapped newline_only rephrased; do
    for seed in 2000 3000 4000; do
      for model in lora40k reference; do
        echo "$model $condition $seed"
      done
    done
  done
  for model in lora40k reference; do echo "$model control 2000"; done
} | xargs -P "$PARALLEL" -L 1 bash -c 'run_job "$0" "$1" "$2"'

if [ -f "$LOGS/FAILED" ]; then
  echo "=== failed jobs ==="
  cat "$LOGS/FAILED"
  exit 1
fi
echo "=== all jobs finished ==="
