"""Evaluate a trained policy (or the scripted pick, as a baseline) on fixed seeds.

Episodes use seeds from so101.rl.EVAL_SEED (1000) up, the same ones the evaluations during training use,
so numbers compare across runs. Exits 1 if the success rate is below --min-success.

    .venv/bin/python -m scripts.evaluate --run runs/reach-20261028-120000
    .venv/bin/python -m scripts.evaluate --run runs/carry.cost-20261028-120000 --episodes 5 --render --speed 0.5
    .venv/bin/python -m scripts.evaluate --run runs/carry.cost-20261028-120000 --model 2000000
    .venv/bin/python -m scripts.evaluate --scripted
    .venv/bin/python -m scripts.evaluate --scripted --task carry.dense
"""

import argparse
import json
import sys
from pathlib import Path

from so101.rl import EVAL_SEED, TASKS, SB3Policy, evaluate, format_stats, make_env, summarize


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="a run folder made by scripts.train")
    source.add_argument("--scripted", action="store_true", help="the scripted pick, in a carry task's action space")
    p.add_argument("--task", choices=[t for t in TASKS if t.startswith("carry.")], default="carry.cost",
                   help="with --scripted: which carry reward to score it on")
    p.add_argument("--model", default="best",
                   help="with --run: best, final, or a checkpoint's step count (e.g. 2000000)")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=EVAL_SEED, help="first episode's seed")
    p.add_argument("--render", action="store_true", help="watch it in a window, in real time")
    p.add_argument("--speed", type=float, default=1.0, help="with --render: playback speed (0.5 = half speed)")
    p.add_argument("--min-success", type=float, default=0.0, help="exit 1 below this success rate")
    args = p.parse_args()

    if args.scripted:
        from scripts.scripted_pick import ScriptedPick

        task, policy = args.task, ScriptedPick(max_move=TASKS[args.task].max_move)
    else:
        task = json.loads((Path(args.run) / "config.json").read_text())["task"]
        policy = SB3Policy.load(args.run, args.model)

    env = make_env(task, args.render, args.speed)
    episodes = evaluate(env, policy, args.episodes, args.seed)
    env.close()
    for e in episodes:
        flags = "".join(f", {k} {e[k]}" for k in ("grasped", "lifted") if k in e)
        done = f"done at step {e['success_step']}" if e["success_step"] else "not done"
        print(f"seed {e['seed']}: {'success' if e['success'] else 'failed':8s} {done}, "
              f"return {e['ret']:.1f}{flags}")
    stats = summarize(episodes)
    print(f"\n{task}: {format_stats(stats)}")
    sys.exit(0 if stats["success"] >= args.min_success else 1)


if __name__ == "__main__":
    main()
