"""Train a PPO policy on a task (see so101.rl.TASKS) in MJX, on a GPU if JAX has one (else the CPU).

The MJX counterpart of scripts/train.py: same tasks, policy and PPO settings where they carry over (see
so101/mjx/ppo.py), but thousands of envs stepped together on the device instead of 8 processes. Runs go
in runs/<task>-mjx-<timestamp>/ (or --name):
  config.json                   the arguments and PPO settings
  tb/                           TensorBoard logs
  checkpoints/<N>.pkl           every --checkpoint-every steps (policy, value net, optimiser, obs stats)
  best.pkl, best.json           the best periodic eval so far
  final.pkl                     at the end, or on Ctrl+C
scripts/evaluate.py --run <run dir> plays a run's policy in the CPU env (and --render shows it).

    .venv/bin/python -m scripts.train_mjx --task reach --steps 2000000
    .venv/bin/python -m scripts.train_mjx --task carry.staged --steps 200000000
    .venv/bin/python -m scripts.train_mjx --resume runs/carry.staged-mjx-20261028-120000 --steps 400000000
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import jax
import numpy as np
from tqdm.auto import tqdm

from so101.mjx import ppo  # first: it has XLA expose the CPU's cores as devices
from so101.mjx.env import Env, start_states_from
from so101.mjx.model import PHYSICS
from so101.rl import EVAL_SEED, TASKS, demo_states, format_stats, make_env


def checkpoints(run_dir):
    return sorted((int(p.stem), p) for p in (Path(run_dir) / "checkpoints").glob("*.pkl"))


def main():
    accelerator = jax.default_backend() != "cpu"
    n_dev = jax.device_count()
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=TASKS, default="reach")
    p.add_argument("--steps", type=int, default=10_000_000, help="total env steps (with --resume, including the run's)")
    p.add_argument("--n-envs", type=int, default=2048 if accelerator else 32 * n_dev,
                   help="envs stepped together, split over the devices (default 2048 on a GPU, 32 per CPU core)")
    p.add_argument("--physics", choices=PHYSICS, default="fast",
                   help="physics preset (so101.mjx.model.PHYSICS): fast for training, match to train in the CPU sim's")
    p.add_argument("--n-steps", type=int, default=32, help="steps per env per update")
    p.add_argument("--batch-size", type=int, help="minibatch size (default n_envs * n_steps / 8)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--min-std", type=float, default=0.2, help="floor on the action noise (std, in action units)")
    p.add_argument("--start-decay", type=float, default=0.75,
                   help="fraction of --steps by which resets from scripted start states have decayed to none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=2_000_000, help="env steps between evaluations")
    p.add_argument("--eval-episodes", type=int, default=128)
    p.add_argument("--checkpoint-every", type=int, default=10_000_000, help="env steps between checkpoints")
    p.add_argument("--name", help="run folder name under runs/ (default <task>-mjx-<timestamp>)")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue this run from its newest checkpoint")
    args = p.parse_args()

    if args.resume:
        run_dir = Path(args.resume)
        config = json.loads((run_dir / "config.json").read_text())
        steps_arg = args.steps if "--steps" in sys.argv else config["steps"]
        for k, v in config.items():  # the run's own task and settings
            setattr(args, k, v)
        args.steps = steps_arg
        if not checkpoints(run_dir):
            raise SystemExit(f"no checkpoints in {run_dir}")
    else:
        run_dir = Path("runs") / (args.name or f"{args.task}-mjx-{time.strftime('%Y%m%d-%H%M%S')}")
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "checkpoints").mkdir()
    batch = args.n_envs * args.n_steps
    args.batch_size = args.batch_size or batch // 8
    cfg = ppo.Config(n_envs=args.n_envs, n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs,
                     learning_rate=args.lr, ent_coef=args.ent_coef, min_std=args.min_std)
    if not args.resume:
        config = dict(vars(args), resume=None, backend="mjx", task_config=repr(TASKS[args.task]), ppo=cfg._asdict())
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    task = TASKS[args.task]
    start_states = None
    if task.starts:  # scripted picks for start states, in the CPU env (see so101.rl.make_env)
        from scripts.scripted_pick import ScriptedPick

        print(f"running {task.starts} scripted picks for start states...", flush=True)
        cpu = make_env(args.task)
        start_states = start_states_from(demo_states(cpu, ScriptedPick(max_move=task.max_move), task.starts),
                                         cpu.unwrapped.model)
        cpu.close()
    env = Env(args.task, start_states=start_states, physics=args.physics)
    trainer = ppo.Trainer(env, cfg)
    print(f"{args.task} ({args.physics} physics): {args.n_envs} envs x {args.n_steps} steps = {batch:,d} per update, over {n_dev} "
          f"{jax.devices()[0].platform.upper()} device(s)", flush=True)

    best = (-1.0, -math.inf)
    if args.resume:
        steps, path = checkpoints(run_dir)[-1]
        # a new seed, so the resumed envs don't replay the episodes the run started with
        ts = trainer.init(jax.random.PRNGKey(args.seed + steps), ppo.load(path))
        if (run_dir / "best.json").exists():
            b = json.loads((run_dir / "best.json").read_text())
            best = (b["success"], b["mean_return"])
        print(f"resuming {run_dir} at {int(ts.steps):,d} steps, training to {args.steps:,d}")
    else:
        ts = trainer.init(jax.random.PRNGKey(args.seed))
        print(f"training {args.task} for {args.steps:,d} steps in {run_dir}")

    from torch.utils.tensorboard import SummaryWriter  # torch is already a dependency (SB3)

    writer = SummaryWriter(str(run_dir / "tb"))
    eval_rng = jax.random.PRNGKey(EVAL_SEED)  # same episodes at every eval, never trained on (different stream)
    steps = int(ts.steps)
    next_eval = (steps // args.eval_every + 1) * args.eval_every
    next_ckpt = (steps // args.checkpoint_every + 1) * args.checkpoint_every
    decay_steps = args.start_decay * args.steps
    bar = tqdm(total=args.steps, initial=steps, unit="step", unit_scale=True)
    start = time.time()
    try:
        while steps < args.steps:
            start_prob = task.start_prob * max(0.0, 1 - steps / decay_steps) if task.starts else 0.0
            t0 = time.time()
            ts, metrics = trainer.update(ts, start_prob)
            metrics = {k: float(v) for k, v in jax.device_get(metrics).items()}
            steps = int(ts.steps)
            bar.update(batch)
            metrics["time/fps"] = batch / (time.time() - t0)
            metrics["train/start_prob"] = start_prob
            for k, v in metrics.items():
                if math.isfinite(v):
                    writer.add_scalar(k, v, steps)
            if steps >= next_eval:
                next_eval += args.eval_every
                stats = ppo.summarize(trainer.evaluate(ts.params, ts.obs_stats, eval_rng, args.eval_episodes))
                for k, v in stats.items():
                    writer.add_scalar(f"eval/{k}", v, steps)
                score = (stats["success"], stats["mean_return"])
                if score > best:
                    best = score
                    ppo.save(run_dir / "best.pkl", ts)
                    (run_dir / "best.json").write_text(json.dumps(dict(stats, steps=steps), indent=2))
                bar.write(f"[{steps:>11,d} steps, {metrics['time/fps']:,.0f}/s] {format_stats(stats)}"
                          f"{' (best)' if score == best else ''}")
            if steps >= next_ckpt:
                next_ckpt += args.checkpoint_every
                ppo.save(run_dir / "checkpoints" / f"{steps}.pkl", ts)
    except KeyboardInterrupt:
        bar.write("interrupted: saving as final")
    bar.close()
    for path in (run_dir / "final.pkl", run_dir / "checkpoints" / f"{steps}.pkl"):  # checkpoint: --resume carries on
        ppo.save(path, ts)
    writer.close()
    print(f"done in {(time.time() - start) / 60:.1f} min at {steps:,d} steps; saved to {run_dir}")


if __name__ == "__main__":
    main()
