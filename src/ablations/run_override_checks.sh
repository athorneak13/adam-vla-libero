#!/usr/bin/env bash
# Pass-through check and a small swap on both models. Same eval settings as src/run_baseline.sh, seed 2000.
set -uo pipefail
source /workspace/adam-vla-libero/setup/env.sh
cd /workspace/adam-vla-libero
LORA=/workspace/adam-vla-libero/checkpoints/lora-goal10-40k-step40000
REF=HuggingFaceVLA/smolvla_libero
RENAME='--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'

run() {  # name policy config task_ids [extra args]
  local name="$1" policy="$2" config="$3" tasks="$4"; shift 4
  echo "=== $name started $(date -u +%FT%TZ) ==="
  python src/ablations/instruction_override.py --instructions="$config" \
    --policy.path="$policy" --policy.device=cuda --policy.n_action_steps=10 \
    --env.type=libero --env.task=libero_goal "--env.task_ids=$tasks" \
    --env.observation_height=256 --env.observation_width=256 \
    --eval.batch_size=10 --eval.n_episodes=50 --seed=2000 \
    --output_dir="/workspace/outputs/override-checks/$name" "$@"
  local status=$?
  echo "=== $name exit $status ==="
  [ "$status" -eq 0 ] || exit "$status"
}

# Tasks 0 and 1 run first in the baseline, so with the same seed they should see the same random stream.
run passthrough-lora "$LORA" configs/instructions/passthrough_0_1.json '[0,1]' "$RENAME"
run swap-lora "$LORA" configs/instructions/swap_1_7.json '[1,7]' "$RENAME"
run swap-reference "$REF" configs/instructions/swap_1_7.json '[1,7]'
