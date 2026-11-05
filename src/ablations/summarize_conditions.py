"""Collect goal counts for every model, condition and seed of the full ablation batch.

Usage: summarize_conditions.py <ablations_root> <out.json>
For each simulated task, lists per-seed counts of episodes in which each scored goal was met at any step.
Run summarize_goal_scores.py first: it validates these logs against the simulator.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    report: dict = {}
    for run in sorted(root.glob("*/*/seed_*")):
        model, condition, seed = run.parts[-3], run.parts[-2], run.name.removeprefix("seed_")
        counts: dict[int, Counter] = defaultdict(Counter)
        for path in (run / "goal_scores").glob("task*_env*.jsonl"):
            for line in path.read_text().splitlines():
                episode = json.loads(line)
                counts[episode["sim_task"]]["episodes"] += 1
                for goal, first_step in episode["first_step_met"].items():
                    counts[episode["sim_task"]][f"goal_{goal}"] += first_step is not None
        tasks = report.setdefault(model, {}).setdefault(condition, {})
        for task_id, counter in sorted(counts.items()):
            for key, value in counter.items():
                tasks.setdefault(str(task_id), {}).setdefault(key, {})[seed] = value
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
