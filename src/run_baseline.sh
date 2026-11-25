#!/usr/bin/env bash
# Real-instruction baseline: 6 Goal tasks x all 50 initial conditions x 3 seeds.
# Seeds are spaced apart because the env seed increments per episode.
# Usage: run_baseline.sh <policy_path> <output_root> [extra lerobot-eval args]
set -uo pipefail
POLICY="${1:?policy path}"
OUT="${2:?output root}"
shift 2
source /workspace/adam-vla-libero/setup/env.sh
cd /workspace/adam-vla-libero

for SEED in 2000 3000 4000; do
  echo "=== seed $SEED started $(date -u +%FT%TZ) ==="
  time lerobot-eval \
    --policy.path="$POLICY" \
    --policy.device=cuda \
    --policy.n_action_steps=10 \
    --env.type=libero \
    --env.task=libero_goal \
    '--env.task_ids=[0,1,2,5,6,7]' \
    --env.observation_height=256 \
    --env.observation_width=256 \
    --eval.batch_size=10 \
    --eval.n_episodes=50 \
    --seed="$SEED" \
    --output_dir="$OUT/seed_$SEED" \
    "$@"
  status=$?
  echo "=== seed $SEED exit $status ==="
  [ "$status" -eq 0 ] || exit "$status"
done
