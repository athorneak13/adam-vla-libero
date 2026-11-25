#!/usr/bin/env bash
# Quick success check on each saved checkpoint while training runs, without pausing it.
# 6 tasks x 10 episodes: enough to decide when to stop, not a reportable result.
# Usage: watch_checkpoints.sh <train_output_dir> <check_output_root> <train_done_file>
set -uo pipefail
TRAIN="${1:?train output dir}"
ROOT="${2:?check output root}"
DONE="${3:?file that appears when training ends}"
source /workspace/adam-vla-libero/setup/env.sh
cd /workspace/adam-vla-libero
TABLE=results/lora_checks.tsv
mkdir -p "$ROOT" results
[ -f "$TABLE" ] || printf 'step\tsuccess_pct\tseconds_per_episode\tper_task_successes\n' > "$TABLE"

evaluate() {
  local name="$1" out="$ROOT/$1"
  echo "=== checking $name $(date -u +%FT%TZ) ==="
  lerobot-eval \
    --policy.path="$TRAIN/checkpoints/$name/pretrained_model" \
    --policy.device=cuda \
    --policy.n_action_steps=10 \
    --env.type=libero \
    --env.task=libero_goal \
    '--env.task_ids=[0,1,2,5,6,7]' \
    --env.observation_height=256 \
    --env.observation_width=256 \
    --eval.batch_size=10 \
    --eval.n_episodes=10 \
    --seed=5000 \
    '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
    --output_dir="$out"
  local status=$?
  echo "=== $name exit $status ==="
  [ "$status" -eq 0 ] || { printf '%s\tFAILED\t\t\n' "$((10#$name))" >> "$TABLE"; return; }
  python - "$out/eval_info.json" "$name" >> "$TABLE" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
overall = info["overall"]
tasks = " ".join(f"{t['task_id']}:{sum(t['metrics']['successes'])}" for t in info["per_task"])
print(f"{int(sys.argv[2])}\t{overall['pc_success']:.1f}\t{overall['eval_ep_s']:.1f}\t{tasks}")
PY
}

while true; do
  finished=0
  [ -f "$DONE" ] && finished=1
  # `last` is repointed only after a checkpoint is fully written.
  latest=$(basename "$(readlink -f "$TRAIN/checkpoints/last" 2>/dev/null)" 2>/dev/null)
  if [[ "$latest" =~ ^[0-9]+$ ]]; then
    for dir in "$TRAIN"/checkpoints/[0-9]*; do
      [ -d "$dir" ] || continue
      name=$(basename "$dir")
      if [ "$((10#$name))" -le "$((10#$latest))" ] && [ ! -d "$ROOT/$name" ]; then
        evaluate "$name"
      fi
    done
  fi
  [ "$finished" -eq 1 ] && break
  sleep 60
done
echo "=== watcher finished ==="
