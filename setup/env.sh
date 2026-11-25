# Source this before running anything: source setup/env.sh
# Paths assume the RunPod layout used for this project (everything under /workspace).
export WORKSPACE="${WORKSPACE:-/workspace}"
source "$WORKSPACE/venvs/vla/bin/activate"

# Headless rendering for MuJoCo/robosuite.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# LIBERO reads $LIBERO_CONFIG_PATH/config.yaml and, if it is missing, asks questions with input(),
# which breaks non-interactive jobs. setup/install.sh writes the config here once.
export LIBERO_CONFIG_PATH="$WORKSPACE/.libero"
