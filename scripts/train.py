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
import math
import sys
import time
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, ProgressBarCallback
from stable_baselines3.common.vec_env import VecNormalize
from tqdm.auto import tqdm

from so101.policy import BoundedMeanPolicy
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
    target_kl=0.02,  # stop an update's epochs early past this: without it carry.cost updates hit KL 1-2
    ent_coef=0.005,  # non-zero entropy prevents action exploration variance from collapsing
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
)


class Schedule(BaseCallback):
    """Before each rollout: keep the action noise at least `min_std` (PPO otherwise shrinks it until the
    policy stops exploring: carry.cost got to 0.05, ~0.5 mm a step), and decay the task's start_prob
    linearly from `start_prob` to 0 at `decay_steps`."""

    def __init__(self, min_std, start_prob, decay_steps):
        super().__init__()
        self.min_log_std = math.log(min_std)
        self.start_prob, self.decay_steps = start_prob, decay_steps

    def _on_rollout_start(self):
        with torch.no_grad():
            self.model.policy.log_std.clamp_(min=self.min_log_std)
        if self.start_prob:
            p = self.start_prob * max(0.0, 1 - self.num_timesteps / self.decay_steps)
            self.training_env.env_method("set_start_prob", p)
            self.logger.record("train/start_prob", p)

    def _on_step(self):
        return True


class CumulativeProgressBar(ProgressBarCallback):
    """tqdm progress bar that starts from the model's resumed step count."""

    def __init__(self, initial=0, total=None):
        super().__init__()
        self.initial = initial
        self.total = total

    def _on_training_start(self) -> None:
        tot = self.total if self.total is not None else self.locals["total_timesteps"]
        self.pbar = tqdm(total=tot, initial=self.initial)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--task", choices=TASKS, default="reach")
    p.add_argument("--steps", type=int, default=1_000_000, help="total env steps (with --resume, including the run's)")
    p.add_argument("--n-envs", type=int, default=8, help="parallel envs, one process each")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=100_000, help="env steps between evaluations")
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--checkpoint-every", type=int, default=500_000, help="env steps between checkpoints")
    p.add_argument("--ent-coef", type=float, default=0.005, help="entropy coefficient for exploration (default 0.005)")
    p.add_argument("--reset-noise", action="store_true", help="reset action exploration noise (log_std) on resume")
    p.add_argument("--min-std", type=float, default=0.2, help="floor on the action noise (std, in action units)")
    p.add_argument("--start-decay", type=float, default=0.75,
                   help="fraction of --steps by which resets from scripted start states have decayed to none")
    p.add_argument("--name", help="run folder name under runs/ (default <task>-<timestamp>)")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue this run from its newest checkpoint")
    args = p.parse_args()
    torch.set_num_threads(2)  # the small MLP doesn't gain from more, and the env processes need the cores

    if args.resume:
        run_dir = Path(args.resume)
        config = json.loads((run_dir / "config.json").read_text())
        args.task = config["task"]
        if "--n-envs" not in sys.argv:
            args.n_envs = config["n_envs"]
        if "--steps" not in sys.argv and "steps" in config:
            args.steps = config["steps"]
        steps = latest_checkpoint(run_dir)
        if steps is None:
            raise SystemExit(f"no checkpoints in {run_dir}")
        model_path, normalize_path = saved_paths(run_dir, steps)
        # a new seed, so the resumed envs don't replay the episodes the run started with
        env = VecNormalize.load(str(normalize_path), make_vec_env(args.task, args.n_envs, args.seed + steps))
        model = PPO.load(model_path, env=env, device="cpu", ent_coef=args.ent_coef)
        if args.reset_noise:
            with torch.no_grad():
                model.policy.log_std.data[:] = torch.tensor([-1.9, -1.9, -1.9, -1.9, -1.9, -0.8], device=model.device)
            if model.policy.log_std in model.policy.optimizer.state:
                model.policy.optimizer.state[model.policy.log_std].clear()
            stds = torch.exp(model.policy.log_std).data.round(decimals=3).tolist()
            print(f"reset action exploration noise: std={stds}")
        print(f"resuming {run_dir} at {model.num_timesteps:,d} steps, training to {args.steps:,d} (ent_coef={args.ent_coef})")
    else:
        run_dir = Path("runs") / (args.name or f"{args.task}-{time.strftime('%Y%m%d-%H%M%S')}")
        run_dir.mkdir(parents=True, exist_ok=False)
        PPO_KWARGS["ent_coef"] = args.ent_coef
        config = dict(vars(args), task_config=repr(TASKS[args.task]), ppo=PPO_KWARGS)  # the task as it was then
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))
        env = VecNormalize(make_vec_env(args.task, args.n_envs, args.seed), gamma=PPO_KWARGS["gamma"])
        model = PPO(BoundedMeanPolicy, env, seed=args.seed, device="cpu", tensorboard_log=str(run_dir), verbose=0,
                    **PPO_KWARGS)
        print(f"training {args.task} for {args.steps:,d} steps in {run_dir}")

    callbacks = CallbackList([
        # save_freq counts calls, one per step of all n_envs envs
        CheckpointCallback(max(args.checkpoint_every // args.n_envs, 1), str(run_dir / "checkpoints"),
                           name_prefix="model", save_vecnormalize=True),
        eval_callback(args.task, run_dir, args.eval_every, args.eval_episodes),
        Schedule(args.min_std, TASKS[args.task].start_prob, args.start_decay * args.steps),
        CumulativeProgressBar(initial=model.num_timesteps, total=args.steps),
    ])
    start = time.time()
    try:
        model.learn(args.steps - model.num_timesteps, callback=callbacks, tb_log_name="tb",
                    reset_num_timesteps=not args.resume, progress_bar=False)
    except KeyboardInterrupt:
        print("interrupted: saving as final_*")
    for model_path, normalize_path in (saved_paths(run_dir, "final"), saved_paths(run_dir, model.num_timesteps)):
        model.save(model_path)  # and as a checkpoint, so --resume carries on from here
        env.save(str(normalize_path))
    env.close()
    print(f"done in {(time.time() - start) / 60:.1f} min at {model.num_timesteps:,d} steps; saved to {run_dir}")


if __name__ == "__main__":
    main()
