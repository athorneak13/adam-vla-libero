"""Smoke test for headless LIBERO rendering, and a check of the LIBERO-Goal premise.

Premise under test: Goal tasks share objects and layout, so the first frame cannot
identify the task and only the instruction can.

Outputs (under --out): first_frames.png, report.json
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image

SIZE = 256


def bddl_section(text: str, name: str) -> str:
    """Return the balanced s-expression that starts with `(:name`."""
    start = text.index(f"(:{name}")
    depth = 0
    for i in range(start, len(text)):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        if depth == 0:
            return re.sub(r"\s+", " ", text[start : i + 1])
    raise ValueError(f"unbalanced section {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--out", type=Path, default=Path("results/goal_suite_check"))
    parser.add_argument("--timing-steps", type=int, default=200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    suite = benchmark.get_benchmark_dict()[args.suite]()
    frames, wrist_frames, tasks, first_states = [], [], [], []

    for i in range(suite.n_tasks):
        task = suite.get_task(i)
        bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        text = bddl_path.read_text()
        init_states = suite.get_task_init_states(i)

        env = OffScreenRenderEnv(bddl_file_name=str(bddl_path), camera_heights=SIZE, camera_widths=SIZE)
        env.seed(0)
        env.reset()
        obs = env.set_init_state(init_states[0])
        frames.append(obs["agentview_image"][::-1].copy())
        wrist_frames.append(obs["robot0_eye_in_hand_image"][::-1].copy())
        first_states.append(np.asarray(init_states[0]))

        step_seconds = None
        if i == 0:
            start = time.perf_counter()
            for _ in range(args.timing_steps):
                env.step([0.0] * 6 + [-1.0])
            step_seconds = (time.perf_counter() - start) / args.timing_steps
        env.close()

        tasks.append(
            {
                "id": i,
                "name": task.name,
                "language": task.language,
                "n_init_states": len(init_states),
                "objects": bddl_section(text, "objects"),
                "fixtures": bddl_section(text, "fixtures"),
                "init": bddl_section(text, "init"),
                "goal": bddl_section(text, "goal"),
                "env_seconds_per_step": step_seconds,
            }
        )
        print(f"[{i}] {task.language!r}\n    goal: {tasks[-1]['goal']}", flush=True)

    frame_stack = np.stack(frames).astype(np.float32)
    n = len(frames)
    frame_diff = np.zeros((n, n))
    for a in range(n):
        for b in range(n):
            frame_diff[a, b] = np.abs(frame_stack[a] - frame_stack[b]).mean()

    same_shape = len({s.shape for s in first_states}) == 1
    state_diff = None
    if same_shape:
        states = np.stack(first_states)
        state_diff = np.abs(states[:, None] - states[None]).max(axis=-1).tolist()

    report = {
        "suite": args.suite,
        "torch": torch.__version__,
        "n_tasks": n,
        "same_objects": len({t["objects"] for t in tasks}) == 1,
        "same_fixtures": len({t["fixtures"] for t in tasks}) == 1,
        "same_init_predicates": len({t["init"] for t in tasks}) == 1,
        "n_distinct_goals": len({t["goal"] for t in tasks}),
        "same_state_shape": same_shape,
        "state_shapes": sorted({str(s.shape) for s in first_states}),
        "mean_abs_pixel_diff_0_255": frame_diff.tolist(),
        "max_abs_init_state_diff": state_diff,
        "tasks": tasks,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2))

    columns = 5
    rows = int(np.ceil(n / columns))
    grid = np.zeros((rows * SIZE * 2, columns * SIZE, 3), dtype=np.uint8)
    for i in range(n):
        row, col = i // columns, i % columns
        grid[row * 2 * SIZE : (row * 2 + 1) * SIZE, col * SIZE : (col + 1) * SIZE] = frames[i]
        grid[(row * 2 + 1) * SIZE : (row * 2 + 2) * SIZE, col * SIZE : (col + 1) * SIZE] = wrist_frames[i]
    Image.fromarray(grid).save(args.out / "first_frames.png")

    off_diagonal = frame_diff[~np.eye(n, dtype=bool)]
    print(
        json.dumps(
            {k: report[k] for k in report if k.startswith(("same_", "n_", "state_shapes"))},
            indent=2,
        )
    )
    print(f"pixel diff between tasks: min {off_diagonal.min():.3f} max {off_diagonal.max():.3f} (0-255 scale)")
    print(f"env seconds/step, no policy: {tasks[0]['env_seconds_per_step']:.4f}")


if __name__ == "__main__":
    main()
