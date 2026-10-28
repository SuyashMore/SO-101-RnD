"""Train a PPO policy on a task (see so101.rl.TASKS) with Stable-Baselines3.

Everything for a run goes in runs/<task>-<timestamp>/ (or --name):
  config.json                   the arguments and PPO settings
  tb_*/                         TensorBoard logs
  checkpoints/model_<N>_steps.zip + model_vecnormalize_<N>_steps.pkl   every --checkpoint-every steps
  best_model.zip + best_vecnormalize.pkl, best.json                    the best periodic eval so far
  final_model.zip + final_vecnormalize.pkl                             at the end
Obs are normalised (VecNormalize), so a model always needs its vecnormalize.pkl; scripts/evaluate.py
loads both. --resume continues a run from its newest checkpoint (after a crash or Ctrl+C, or to train
longer), up to --steps in all, with the run's own task and PPO settings.

    .venv/bin/python -m scripts.train --task reach --steps 500000
    .venv/bin/python -m scripts.train --task carry.cost --steps 20000000
    .venv/bin/python -m scripts.train --resume runs/carry.cost-20261028-120000 --steps 30000000
    .venv/bin/tensorboard --logdir runs
"""

import argparse
import json
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import VecNormalize

from so101.rl import TASKS, eval_callback, latest_checkpoint, make_vec_env, saved_paths

# PPO settings, per task where they differ. Rollouts of n_steps per env, n_envs envs: 512 x 8 = 4096 steps
# (20 episodes of 200 steps) per update.
PPO_KWARGS = dict(
    n_steps=512,
    batch_size=512,
    n_epochs=10,
    learning_rate=3e-4,
    gamma=0.99,  # looks ~100 steps (5 s) ahead
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=TASKS, default="reach")
    p.add_argument("--steps", type=int, default=1_000_000, help="total env steps (with --resume, including the run's)")
    p.add_argument("--n-envs", type=int, default=8, help="parallel envs, one process each")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100_000, help="env steps between evaluations")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--checkpoint-every", type=int, default=500_000, help="env steps between checkpoints")
    p.add_argument("--name", help="run folder name under runs/ (default <task>-<timestamp>)")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue this run from its newest checkpoint")
    args = p.parse_args()
    torch.set_num_threads(2)  # the small MLP doesn't gain from more, and the env processes need the cores

    if args.resume:
        run_dir = Path(args.resume)
        config = json.loads((run_dir / "config.json").read_text())
        args.task, args.n_envs = config["task"], config["n_envs"]
        steps = latest_checkpoint(run_dir)
        if steps is None:
            raise SystemExit(f"no checkpoints in {run_dir}")
        model_path, normalize_path = saved_paths(run_dir, steps)
        # a new seed, so the resumed envs don't replay the episodes the run started with
        env = VecNormalize.load(str(normalize_path), make_vec_env(args.task, args.n_envs, args.seed + steps))
        model = PPO.load(model_path, env=env, device="cpu")
        print(f"resuming {run_dir} at {model.num_timesteps:,d} steps, training to {args.steps:,d}")
    else:
        run_dir = Path("runs") / (args.name or f"{args.task}-{time.strftime('%Y%m%d-%H%M%S')}")
        run_dir.mkdir(parents=True, exist_ok=False)
        config = dict(vars(args), task_config=repr(TASKS[args.task]), ppo=PPO_KWARGS)  # the task as it was then
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        env = VecNormalize(make_vec_env(args.task, args.n_envs, args.seed), gamma=PPO_KWARGS["gamma"])
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", tensorboard_log=str(run_dir), verbose=0,
                    **PPO_KWARGS)
        print(f"training {args.task} for {args.steps:,d} steps in {run_dir}")

    callbacks = CallbackList([
        # save_freq counts calls, one per step of all n_envs envs
        CheckpointCallback(max(args.checkpoint_every // args.n_envs, 1), str(run_dir / "checkpoints"),
                           name_prefix="model", save_vecnormalize=True),
        eval_callback(args.task, run_dir, args.eval_every, args.eval_episodes),
    ])
    start = time.time()
    try:
        model.learn(args.steps - model.num_timesteps, callback=callbacks, tb_log_name="tb",
                    reset_num_timesteps=not args.resume, progress_bar=True)
    except KeyboardInterrupt:
        print("interrupted: saving as final_*")
    for model_path, normalize_path in (saved_paths(run_dir, "final"), saved_paths(run_dir, model.num_timesteps)):
        model.save(model_path)  # and as a checkpoint, so --resume carries on from here
        env.save(str(normalize_path))
    env.close()
    print(f"done in {(time.time() - start) / 60:.1f} min at {model.num_timesteps:,d} steps; saved to {run_dir}")


if __name__ == "__main__":
    main()
