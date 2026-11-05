"""Summarize a multi-seed lerobot-eval run: per-task success, spread, and seed agreement.

Usage: summarize_eval.py <run_root> <out.json>
Expects <run_root>/seed_*/eval_info.json. Assumes episode i uses initial condition i.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    by_task: dict[int, dict[str, list[bool]]] = {}
    timing = {}
    for path in sorted(root.glob("seed_*/eval_info.json")):
        info = json.loads(path.read_text())
        timing[path.parent.name] = info["overall"]["eval_ep_s"]
        for task in info["per_task"]:
            by_task.setdefault(task["task_id"], {})[path.parent.name] = task["metrics"]["successes"]

    tasks = {}
    for task_id, seeds in sorted(by_task.items()):
        # rows are seeds, columns are initial conditions
        outcomes = np.array([seeds[name] for name in sorted(seeds)], dtype=int)
        rates = outcomes.mean(axis=1)
        k, n = int(outcomes.sum()), int(outcomes.size)
        p = k / n
        n_seeds = outcomes.shape[0]
        per_start = outcomes.sum(axis=0)
        low, high = wilson(k, n)
        tasks[task_id] = {
            "per_seed_success": rates.tolist(),
            "mean_success": float(rates.mean()),
            "sd_across_seeds": float(rates.std(ddof=1)),
            "pooled": [k, n],
            "wilson_95": [low, high],
            "seed_agreement": float(((per_start == 0) | (per_start == n_seeds)).mean()),
            # Agreement if each episode were an independent coin flip at the task's rate.
            "agreement_if_independent": p**n_seeds + (1 - p) ** n_seeds,
            "starts_failing_all_seeds": int((per_start == 0).sum()),
            "first_20_starts_success": float(outcomes[:, :20].mean()),
            "last_30_starts_success": float(outcomes[:, 20:].mean()),
        }
    summary = {"run": str(root), "seconds_per_episode": timing, "tasks": tasks}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    for task_id, t in tasks.items():
        print(
            f"task {task_id}: {t['mean_success']:.3f} sd {t['sd_across_seeds']:.3f} "
            f"agree {t['seed_agreement']:.2f} vs chance {t['agreement_if_independent']:.2f} "
            f"first20 {t['first_20_starts_success']:.3f} last30 {t['last_30_starts_success']:.3f} "
            f"always-fail {t['starts_failing_all_seeds']}"
        )


if __name__ == "__main__":
    main()
