#!/usr/bin/env bash
# Composition: new object + destination combinations, simulated on task 6. Settings match src/run_baseline.sh.
# Finished jobs are skipped, so rerunning resumes the batch.
# Usage: run_composition.sh "<seeds>" "<models>" <out_root> [jobs_at_once]   (models: reference lora40k)
set -uo pipefail
SEEDS="${1:?usage: run_composition.sh \"<seeds>\" \"<models>\" <out_root> [jobs_at_once]}"
MODELS="${2:?models}"
export ROOT="${3:?out_root}"
PARALLEL="${4:-3}"
source /workspace/adam-vla-libero/setup/env.sh
# The pod's CPU quota is 27 cores but libraries see 256 and spawn a thread per core, which gets the jobs throttled.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
cd /workspace/adam-vla-libero
export LOGS="/workspace/logs/$(basename "$ROOT")"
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
    --instructions="configs/instructions/composition/$condition.json" \
    --policy.path="$policy" --policy.device=cuda --policy.n_action_steps=10 \
    --env.type=libero --env.task=libero_goal '--env.task_ids=[6]' \
    --env.observation_height=256 --env.observation_width=256 \
    --eval.batch_size=10 --eval.n_episodes=50 --seed="$seed" \
    --output_dir="$out" "${rename[@]}" > "$LOGS/$name.log" 2>&1
  local status=$?
  echo "end $name exit $status $(date -u +%T)"
  [ "$status" -eq 0 ] || echo "$name" >> "$LOGS/FAILED"
}
export -f run_job

for seed in $SEEDS; do
  for condition in cheese_on_plate cheese_on_stove cheese_on_cabinet; do
    for model in $MODELS; do
      echo "$model $condition $seed"
    done
  done
done | xargs -P "$PARALLEL" -L 1 bash -c 'run_job "$0" "$1" "$2"'

if [ -f "$LOGS/FAILED" ]; then
  echo "=== failed jobs ==="
  cat "$LOGS/FAILED"
  exit 1
fi
echo "=== all jobs finished ==="
