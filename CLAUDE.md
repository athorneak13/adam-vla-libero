# CLAUDE.md — adam-vla-libero (VLA-1)

## Project in one line
Fine-tune SmolVLA on a small LIBERO task set, then measure whether the policy actually uses language.
**The deliverable is the language-ablation analysis (`docs/analysis.md`), not the success rate.**

## Scope rules (do not expand without asking)
- Base model: SmolVLA (`lerobot/smolvla_base`, ~450M params) via LeRobot. No OpenVLA unless explicitly decided.
- Benchmark: LIBERO, **one suite, 4–6 tasks**. Not all four suites.
- Compute budget: ~15 GPU-hours total (RunPod). Prefer short runs; stop pods when idle.
- If tempted to add a suite, model, or method: stop and ask.

## Environment
- Runs on a **RunPod GPU pod**. Claude Code runs in the VS Code extension over Remote-SSH, **not** in `tmux`, so **start every long job in `tmux`** explicitly; a dropped connection can end the extension session.
- Keep repo, datasets, checkpoints, and the Python env under **`/workspace`** (persistent volume); anything else may be wiped when the pod stops.
- Fresh pod: `bash setup/install.sh` (apt EGL libs, uv venv at `/workspace/venvs/vla`, LeRobot pinned and hash-checked, `peft==0.21.2`, LIBERO config written to `/workspace/.libero` without its interactive prompt, LIBERO assets to `~/.cache/libero/assets`). Then `source setup/env.sh` before every run. Verified end to end on a fresh H100 pod, Nov 25 2026: install, `src/evaluate.sh lora` (smoke) and `src/run_lora.sh` (20 steps) all passed.
- Gotchas found in that check: LeRobot's `[smolvla,libero]` extras don't include `peft` (the LoRA adapter won't load without it); `WANDB_MODE=offline` doesn't override `--wandb.enable=true`, pass `--wandb.enable=false`; on a network `/workspace` each run spends ~6 min importing and the first training step took 49 min (dataset download), and eval ran ~10x slower per step than on the original pods (cause not verified; `OMP_NUM_THREADS` not set is a suspect).
- The old `/workspace/env.sh` and `restore-home.sh` were lost with the first pod and are replaced by `setup/`.
- LeRobot is at `/workspace/lerobot`, **pinned to tag `v0.6.1`** (`7e241bd`), editable install. Don't move the pin without asking.
- `/workspace` is a network filesystem: 200 small-file creates took 0.78s vs 0.03s on local disk (one test). If data loading is slow, copy the dataset to local disk at startup.
- If the native install fights back for >3 hours, switch to the LeRobot Docker image.

## Repo layout
```
adam-vla-libero/
├── README.md              # results + language-ablation table + rollout videos
├── configs/smolvla_libero_<suite>.yaml
├── src/
│   ├── finetune.py        # thin wrapper around lerobot-train
│   ├── evaluate.py        # thin wrapper around lerobot-eval
│   └── ablations/
│       ├── scrambled_instruction.py
│       └── rephrased_instruction.py
├── results/
├── media/                 # before/after rollout videos — do not skip
└── docs/analysis.md       # the two-pager
```
Wrap LeRobot's CLIs; do not reimplement training or evaluation.

## Commands (from LeRobot LIBERO/SmolVLA docs — verify flags against the installed version)
```bash
# Install: bash setup/install.sh   (see Environment)
lerobot-train --policy.path=lerobot/smolvla_base --dataset.repo_id=lerobot/libero \
  --output_dir=/workspace/outputs/<run> --batch_size=64 --steps=<N> --policy.device=cuda --wandb.enable=true
lerobot-eval --policy.path=<checkpoint> --env.type=libero --env.task=<suite> \
  --eval.batch_size=1 --eval.n_episodes=<N> --policy.n_action_steps=<k>
```
Reference checkpoint for sanity checks: `HuggingFaceVLA/smolvla_libero` (already fine-tuned on LIBERO).

## Evaluation rules
- **Pin and report** `n_action_steps` (results differ a lot: 1 vs 10 vs 50), episodes per task, and seeds.
- At least **3 evaluation seeds**; report per-task success rates with spread.
- Record before/after rollout videos.

- LeRobot's default `n_action_steps` is 50 (`configuration_smolvla.py` L30), so always set it explicitly.
- LIBERO-Goal episodes cap at 300 steps (`envs/libero.py` L101). Env alone took 0.042 s/step (one env, two cameras at 256px, no policy), so about 12.6s per full-length episode before inference.

## Experiments (spec §2.3)
The instruction reaches the policy through `env.call("task_description")` (`scripts/lerobot_eval.py` L250, L281), set from `task.language` (`envs/libero.py` L180). `LiberoEnv` has no config field for overriding it; this is the likely hook point for the ablations.

1. **Scrambled / empty instruction** — replace instruction with another Goal task's instruction, and with `""`. Score success on both the original and the instructed task, if both goals can be checked in one episode (not yet verified).
2. **Rephrased instruction** — same task, unseen wording ("pick up the black bowl" → "grasp the dark bowl").
3. **Composition** — familiar elements in an unfamiliar combination, if the suite allows.
Related prior work: LIBERO-Plus (arXiv 2510.13626), LIBERO-PRO. **Not cited in `docs/analysis.md`**: Adam's rule is to mention them only after reading the papers to verify any claim about them (Nov 24 2026).

## Verified architecture facts (read from `src/lerobot/policies/smolvla/`, Nov 2026)
Re-read at `v0.6.1`: LM truncation, layer alternation, adapters, att-mask values, flow matching, config defaults. **Not re-read at the pin:** backbone internals (patch size, pixel shuffle, head layout), image resize, and the normalization/padding details.
- Backbone `SmolVLM2-500M-Video-Instruct`. Images resized/padded to 512×512.
- Vision encoder: patch 16 → 1024 patches × 768, 12 blocks; pixel shuffle `scale_factor=4` → **64 tokens/image**; projector → 960.
- Prefix rows: 64 per camera + instruction (`tokenizer_max_length=48`) + 1 state token, width 960.
- LM: 32 layers in the checkpoint, **truncated to first 16** (`smolvlm_with_expert.py` L104).
- Action expert: width 960 × 0.75 = **720**, 16 layers, same head layout as the VLM (15 Q heads, 5 K/V heads, head_dim 64).
- Layer types (`layer_idx % self_attn_every_n_layers`, default 2; `smolvlm_with_expert.py` L439–443): **even = joint attention** over [prefix; actions] (L220–289); **odd = cross-attention**, actions query the VLM's K/V passed through an expert-owned 320→320 adapter (from L290, adapters created L122–136). While filling the prefix cache, every layer runs self-attention over the prefix.
- Mask (`common/vla_utils.py::make_att_2d_masks`): images+language bidirectional; state sees prefix; **actions causal among themselves**; VLM rows never see actions → prefix K/V cached across denoising steps.
- Flow matching: `chunk_size=50`, `num_steps=10` denoising steps, actions/state MEAN_STD normalized, padded to 32 dims (LIBERO uses 7).
- Default trainable params: `freeze_vision_encoder=True`, `train_expert_only=True` → VLM frozen; expert + state projection train.
- Time convention: **t=1 is noise, t=0 is actions**. `x_t = t·noise + (1−t)·actions`, target `u_t = noise − actions` (`modeling_smolvla.py` L700–701). Training samples t from Beta(1.5, 1) × 0.999 + 0.001 (L550). Sampling is Euler from t=1 with `dt = −1/num_steps` (`common/flow_matching.py` L96–117).
- Time embedding: sinusoidal, expanded per action row, concatenated with the action embedding, then passed through an MLP with SiLU (`modeling_smolvla.py` L658–672). Exact frequency range not recorded here.

## Decisions
- **Suite: LIBERO-Goal** (`libero_goal`), chosen Nov 2026; the spec's config names LIBERO-Spatial. Check in `src/check_goal_suite.py`, output in `results/goal_suite_check/`: all 10 tasks have identical objects, fixtures and init predicates, and 10 distinct goals. First states vary about as much between tasks as within one (~0.05 max abs difference). This is not proof of no leakage: nobody has tried to classify the task from the first frame.

- **Tasks: 0, 1, 2, 5, 6, 7** (drawer, bowl on stove, wine bottle, plate, cream cheese, stove knob), chosen Nov 2026 from a 200-episode screening of the reference checkpoint (`/workspace/outputs/eval-screening`, seed 1000, first 20 initial conditions). Criteria: at least 70% success, then variety of object and action. Task 4 (19/20) was dropped for variety. Screening scores are not reportable.
- **Baseline design:** `src/run_baseline.sh`: 6 tasks × all 50 initial conditions × seeds 2000/3000/4000, `n_action_steps=10`, `batch_size=10`, 256px. Ablations must use the same settings.

- **Own model:** LoRA (PEFT defaults, `r=16`, 742,656 trainable params) on all 10 Goal tasks, 40k steps; step 40000 was pre-specified as final. `n_action_steps=10` is used for every eval.
- **Pod CPU quota is 27.2 cores** (`/sys/fs/cgroup/cpu/cpu.cfs_quota_us`) although `nproc` says 256. Set `OMP_NUM_THREADS=1` (and the BLAS/tokenizer equivalents) for parallel evals, or jobs get throttled (3 parallel jobs went from 85 to ~37 min).

## Results so far (Nov 5 2026; raw per-episode logs in `results/raw/`, all validated against the simulator)
- Baselines, 900 episodes each: reference 78.1%, LoRA 40k 50.0%, base before fine-tuning 0%.
- Ablations via `src/ablations/instruction_override.py` (counts in `results/ablation_goal_counts.json`): swapped instruction → original goal 0/900 on both models, swapped-in goal 48.4% (LoRA, 436/900) / 82.6% (reference, 743/900), close to each goal's own baseline; newline-only (`""` tokenizes to `"\n"`) → 0/900 and 3/900; rephrased (one mild rewording per task) → 16.6% / 35.1%; control → partner goal never met by accident.
- Rephrased videos (Adam's read): failures are mostly the right goal executed worse (plate: caught on cabinet; stove: near-misses on the knob). Successful rephrased stove runs (reference) take a median of 124 steps vs 71 (control, seed 2000); LoRA shows no slowdown (82 vs 87).
- Composition (reference only, sim task 6, 3 seeds × 50; `results/composition/tracked_summary.json`): "cream cheese" + plate/stove/cabinet top. The gripper gets closest to the named destination in each case. The object chosen depends on the destination: cheese lifted in 0/150 (cabinet), 21/150 (plate), 53/150 (stove), bowl lifted in 80, 15 and 12. Requested goal met 2/450.

## Open decisions
- None. Decided Nov 24 2026: no more pod experiments; more wordings per rephrased task is listed in `docs/analysis.md` as a next step only.

## How to work with Adam
- One step at a time; show tensor shapes and small concrete examples when explaining.
- Flag anything not verified in code or docs. Don't present inferences as facts.
- Direct, technically dense; no padding.
