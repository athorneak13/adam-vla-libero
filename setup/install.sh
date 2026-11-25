#!/usr/bin/env bash
# One-time environment setup on a fresh GPU pod (Ubuntu 24.04, CUDA 12.8 image), run as root.
# Usage: bash setup/install.sh        (from the repo root, with the repo at /workspace/adam-vla-libero)
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
LEROBOT_TAG=v0.6.1
LEROBOT_COMMIT=7e241bd

# EGL for headless MuJoCo rendering.
apt-get update -qq
apt-get install -y -qq libegl1 libegl-mesa0 libgles2 git curl

# uv, then a Python 3.12 venv.
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -d "$WORKSPACE/venvs/vla" ] || uv venv "$WORKSPACE/venvs/vla" --python 3.12

# LeRobot, pinned.
[ -d "$WORKSPACE/lerobot" ] || git clone -q https://github.com/huggingface/lerobot "$WORKSPACE/lerobot"
git -C "$WORKSPACE/lerobot" checkout -q "$LEROBOT_TAG"
actual=$(git -C "$WORKSPACE/lerobot" rev-parse --short=7 HEAD)
[ "$actual" = "$LEROBOT_COMMIT" ] || { echo "LeRobot is at $actual, expected $LEROBOT_COMMIT"; exit 1; }
# peft: the LoRA adapter was saved with peft 0.21.2 (checkpoints/.../adapter_config.json).
VIRTUAL_ENV="$WORKSPACE/venvs/vla" uv pip install -q -e "$WORKSPACE/lerobot[smolvla,libero,peft]" "peft==0.21.2"

# LIBERO config, written without the interactive prompt (answer N = default paths).
source "$(dirname "$0")/env.sh"
mkdir -p "$LIBERO_CONFIG_PATH"
[ -f "$LIBERO_CONFIG_PATH/config.yaml" ] || echo n | python -c "import libero.libero" >/dev/null
# LIBERO assets (meshes, textures) download from the Hugging Face Hub on first use; fetch them now.
python -c "from libero.libero import get_assets_path; print('LIBERO assets:', get_assets_path())"

echo "Setup done. Run: source setup/env.sh"
