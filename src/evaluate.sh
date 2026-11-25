#!/usr/bin/env bash
# One-command evaluation with the reported baseline settings: 6 LIBERO-Goal tasks x 50 starting states
# x 3 seeds (2000, 3000, 4000), n_action_steps=10, 256px. Wraps src/run_baseline.sh (lerobot-eval).
# Usage: src/evaluate.sh <lora|reference|base> <output_root> [extra lerobot-eval args]
#   lora      the LoRA adapter in checkpoints/ (loads on top of lerobot/smolvla_base)
#   reference HuggingFaceVLA/smolvla_libero
#   base      lerobot/smolvla_base with no LIBERO training
set -euo pipefail
cd "$(dirname "$0")/.."
RENAME='--rename_map={"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
case "${1:-}" in
  lora)      POLICY="$PWD/checkpoints/lora-goal10-40k-step40000"; EXTRA=("$RENAME") ;;
  reference) POLICY=HuggingFaceVLA/smolvla_libero; EXTRA=() ;;
  base)      POLICY=lerobot/smolvla_base; EXTRA=("$RENAME") ;;
  *) sed -n '2,8p' "$0"; exit 1 ;;
esac
OUT="${2:?output root}"
exec src/run_baseline.sh "$POLICY" "$OUT" "${EXTRA[@]}" "${@:3}"
