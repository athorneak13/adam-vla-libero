"""Summarize goal_scores for runs of instruction_override.py, and validate them against eval_info.json.

Usage: summarize_goal_scores.py <run_dir> [<run_dir> ...]
Prints, per simulated task, how many episodes met each scored goal at any step. Exits non-zero if an
episode is missing or a task's own goal disagrees with the simulator's success.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main() -> int:
    problems = 0
    for run in map(Path, sys.argv[1:]):
        print(f"== {run}")
        sim = {
            t["task_id"]: dict(zip(t["metrics"]["seeds"], t["metrics"]["successes"], strict=True))
            if "seeds" in t["metrics"]
            else t["metrics"]["successes"]
            for t in json.loads((run / "eval_info.json").read_text())["per_task"]
        }
        by_task = defaultdict(list)
        for path in sorted((run / "goal_scores").glob("task*_env*.jsonl")):
            for line in path.read_text().splitlines():
                episode = json.loads(line)
                by_task[episode["sim_task"]].append(episode)

        for task_id, episodes in sorted(by_task.items()):
            episodes.sort(key=lambda e: e["init_state"])
            successes = sim[task_id]
            met = defaultdict(int)
            for episode in episodes:
                for goal, step in episode["first_step_met"].items():
                    met[goal] += step is not None
            counts = ", ".join(f"goal {goal}: {count}/{len(episodes)}" for goal, count in sorted(met.items()))
            print(f"sim task {task_id}: sim success {sum(successes)}/{len(successes)}; met {counts}")
            if len(episodes) != len(successes):
                print(f"  PROBLEM: logged {len(episodes)} episodes, simulator ran {len(successes)}")
                problems += 1
            if str(task_id) in met and met[str(task_id)] != sum(successes):
                print(f"  PROBLEM: own goal met {met[str(task_id)]} times, simulator counted {sum(successes)}")
                problems += 1
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
