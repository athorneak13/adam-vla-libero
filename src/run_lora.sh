#!/usr/bin/env bash
# LoRA fine-tune of lerobot/smolvla_base on all 10 LIBERO-Goal tasks, with SmolVLA's default PEFT targets.
# PEFT turns on when any --peft.* flag is present; r and lora_alpha stay at their defaults.
# Usage: run_lora.sh <steps> <output_dir> [extra lerobot-train args]
set -uo pipefail
STEPS="${1:?steps}"
OUT="${2:?output dir}"
shift 2
source /workspace/adam-vla-libero/setup/env.sh
cd /workspace/adam-vla-libero

CONFIG=configs/goal_10task_episodes.json
REVISION=$(python -c "import json; print(json.load(open('$CONFIG'))['revision'])")
EPISODES=$(python -c "import json; print(json.dumps(json.load(open('$CONFIG'))['episodes'], separators=(',', ':')))")

time lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --peft.method_type=LORA \
  --dataset.repo_id=lerobot/libero \
  --dataset.revision="$REVISION" \
  --dataset.video_backend=torchcodec \
  "--dataset.episodes=$EPISODES" \
  '--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --policy.empty_cameras=1 \
  --output_dir="$OUT" \
  --batch_size=64 \
  --steps="$STEPS" \
  --num_workers=8 \
  --seed=1000 \
  --wandb.enable=true \
  --wandb.project=adam-vla-libero \
  --wandb.disable_artifact=true \
  "$@"
