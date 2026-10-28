"""RL plumbing shared by scripts/train.py and scripts/evaluate.py: the tasks, env factories, evaluation.

A task is an env plus the action space the policy acts in (always TipActionWrapper in delta mode: small
moves of the gripper, as scripted_pick acts). `evaluate` runs any policy (a callable obs -> action, with an
optional `reset()`) on fixed seeds, so learned policies, the scripted pick and different runs all get
scored the same way.
"""

import functools
import json
import pickle
from dataclasses import dataclass, field, replace
from pathlib import Path

import gymnasium as gym
import numpy as np

import so101.pick  # noqa: F401  (registers SO101Pick-v0)
import so101.reach  # noqa: F401  (registers SO101Reach-v0)
from so101.goals import GOALS
from so101.ik import PoseIK, PositionIK
from so101.wrappers import TipActionWrapper

EVAL_SEED = 1000  # evaluation episodes use seeds EVAL_SEED, EVAL_SEED + 1, ...; training never resets to these


@dataclass
class Task:
    env_id: str
    env_kwargs: dict = field(default_factory=dict)
    solver: object = PositionIK
    max_move: float = 0.02  # m per step: 0.4 m/s at 20 Hz
    max_turn: float = 0.1  # rad per step (with PoseIK)
    starts: int = 0  # scripted picks each training env runs at startup, for start states (see make_env)
    start_prob: float = 0.0  # chance a training reset starts from one; scripts/train.py decays it to 0


# "reach" (tip position only: a quick check that training works), then "<goal>.<reward>" for every goal
# and reward in so101.goals, acting with tip pose + gripper: e.g. "carry.cost". A new goal or reward there
# is a new task here. For other settings, add a task by hand, e.g.
#   "carry.cost-drag2": Task("SO101Pick-v0", dict(goal="carry", reward=functools.partial(Cost, drag_weight=0.5)),
#                            solver=PoseIK)
# Cube tasks move up to 1 cm a step, as the scripted pick does: at 2 cm the arm lags its targets and the
# policy learns bang-bang actions.
TASKS = {"reach": Task("SO101Reach-v0")}
TASKS.update({f"{g}.{r}": Task("SO101Pick-v0", dict(goal=g, reward=r), solver=PoseIK, max_move=0.01)
              for g, goal in GOALS.items() for r in goal.rewards})
for _t in ("carry.staged", "lift.simple"):
    TASKS[_t] = replace(TASKS[_t], starts=50, start_prob=0.5)


def make_env(task, render=False, speed=1.0, train=False):
    """One env for `task` (a TASKS key), acting in its tip-pose action space. With `train` and a task with
    `starts`, it first runs that many scripted picks and keeps every step as a start state (see
    SO101PickEnv), so training practises grasping and carrying before the policy gets there itself."""
    t = TASKS[task]
    env = gym.make(t.env_id, render_mode="human" if render else None, playback_speed=speed, **t.env_kwargs)
    env = TipActionWrapper(env, solver=t.solver, mode="delta", max_move=t.max_move, max_turn=t.max_turn)
    if train and t.starts:
        from scripts.scripted_pick import ScriptedPick

        env.unwrapped.start_states = demo_states(env, ScriptedPick(max_move=t.max_move), t.starts)
        env.unwrapped.start_prob = t.start_prob
    return env


def demo_states(env, policy, episodes):
    """env.unwrapped.snapshot() after every step of `episodes` episodes of `policy`, from random seeds
    (never the evaluation ones)."""
    states = []
    for seed in np.random.default_rng().integers(EVAL_SEED + 1_000_000, 2**31, episodes):
        obs, _ = env.reset(seed=int(seed))
        policy.reset()
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
            if not done:
                states.append(env.unwrapped.snapshot())
    return states


def make_vec_env(task, n_envs, seed=0):
    """`n_envs` copies of the task, each in its own process, for training."""
    from stable_baselines3.common.env_util import make_vec_env as sb3_make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    return sb3_make_vec_env(functools.partial(make_env, task, train=True), n_envs=n_envs, seed=seed,
                            vec_env_cls=SubprocVecEnv)


class SB3Policy:
    """A trained SB3 model as a policy: normalises the obs as in training, then its deterministic action."""

    def __init__(self, model, normalize=None):
        self.model, self.normalize = model, normalize

    def __call__(self, obs):
        if self.normalize is not None:
            obs = self.normalize.normalize_obs(obs)
        return self.model.predict(obs, deterministic=True)[0]

    @classmethod
    def load(cls, run_dir, which="best"):
        """A model saved in `run_dir` by scripts/train.py: `which` is "best", "final", or a checkpoint's
        step count (e.g. 2000000, for checkpoints/model_2000000_steps.zip)."""
        from stable_baselines3 import PPO

        model_path, normalize_path = saved_paths(run_dir, which)
        with open(normalize_path, "rb") as f:
            normalize = pickle.load(f)
        return cls(PPO.load(model_path, device="cpu"), normalize)


def saved_paths(run_dir, which):
    """(model .zip, VecNormalize .pkl) of the `which` model in `run_dir` (see SB3Policy.load)."""
    run_dir = Path(run_dir)
    if which in ("best", "final"):
        return run_dir / f"{which}_model.zip", run_dir / f"{which}_vecnormalize.pkl"
    # as SB3's CheckpointCallback names them
    return (run_dir / "checkpoints" / f"model_{which}_steps.zip",
            run_dir / "checkpoints" / f"model_vecnormalize_{which}_steps.pkl")


def latest_checkpoint(run_dir):
    """Step count of the newest checkpoint in `run_dir`, or None."""
    steps = [int(f.stem.split("_")[1]) for f in (Path(run_dir) / "checkpoints").glob("model_*_steps.zip")]
    return max(steps, default=None)


def run_episode(env, policy, seed):
    """One episode of `policy` from `seed`; a dict of how it went (see `evaluate`)."""
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    ep = dict(seed=seed, ret=0.0, steps=0, success_step=None, self_collisions=0, ground_collisions=0, terms={})
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        done = terminated or truncated
        ep["ret"] += reward
        ep["steps"] += 1
        ep["self_collisions"] += info["self_collision"]
        ep["ground_collisions"] += info["ground_collision"]
        for name, value in info.get("reward_terms", {}).items():
            ep["terms"][name] = ep["terms"].get(name, 0.0) + value
        if info["success"] and ep["success_step"] is None:  # the goal's success latches: this is when it was done
            ep["success_step"] = ep["steps"]
        for flag in ("grasped", "lifted"):  # cube tasks only: did it ever happen
            if flag in info:
                ep[flag] = ep.get(flag, False) or bool(info[flag])
    ep["success"] = bool(info["success"])
    ep["final_info"] = info
    return ep


def evaluate(env, policy, episodes=50, seed=EVAL_SEED):
    """Run `policy` for `episodes` episodes, from seeds `seed`, `seed` + 1, ...; one dict per episode with
    its return, steps, success, success_step (when it was done, or None), collision step counts, terms
    (each reward term summed over the episode) and, for cube tasks, grasped / lifted (ever)."""
    return [run_episode(env, policy, seed + i) for i in range(episodes)]


def summarize(episodes):
    """Rates and means over `evaluate`'s episodes."""
    n = len(episodes)
    stats = dict(success=sum(e["success"] for e in episodes) / n,
                 mean_return=float(np.mean([e["ret"] for e in episodes])))
    for flag in ("grasped", "lifted"):
        if flag in episodes[0]:
            stats[flag] = sum(e[flag] for e in episodes) / n
    reached = [e["success_step"] for e in episodes if e["success_step"] is not None]
    stats["steps_to_success"] = float(np.mean(reached)) if reached else float("nan")
    stats["self_collisions"] = float(np.mean([e["self_collisions"] for e in episodes]))
    stats["ground_collisions"] = float(np.mean([e["ground_collisions"] for e in episodes]))
    stats["mean_steps"] = float(np.mean([e["steps"] for e in episodes]))
    for name in sorted({name for e in episodes for name in e["terms"]}):  # what the return was made of
        stats[f"reward/{name}"] = float(np.mean([e["terms"].get(name, 0.0) for e in episodes]))
    return stats


def format_stats(stats):
    rates = ("success", "grasped", "lifted")
    parts = [f"{k} {stats[k]:.0%}" for k in rates if k in stats]
    parts += [f"return {stats['mean_return']:.1f}", f"steps to success {stats['steps_to_success']:.0f}",
              f"collision steps self {stats['self_collisions']:.1f} ground {stats['ground_collisions']:.1f}"]
    terms = [f"{k.split('/')[1]} {v:.1f}" for k, v in stats.items() if k.startswith("reward/")]
    return ", ".join(parts) + (f"; return from {', '.join(terms)}" if terms else "")


def eval_callback(task, run_dir, every, episodes):
    """SB3 callback: every `every` env steps, evaluate the deterministic policy (on EVAL_SEED onwards),
    log eval/* to TensorBoard and save the best so far (by success, then return) as best_* in `run_dir`,
    with its score in best.json (so a resumed run only replaces it with a better one)."""
    from stable_baselines3.common.callbacks import BaseCallback

    best_file = Path(run_dir) / "best.json"

    class EvalCallback(BaseCallback):
        def _init_callback(self):
            self.env = make_env(task)
            self.best = (-1.0, -np.inf)
            if best_file.exists():
                saved = json.loads(best_file.read_text())
                self.best = (saved["success"], saved["mean_return"])
            self.next_eval = (self.model.num_timesteps // every + 1) * every  # resumed runs start part way

        def _on_step(self):
            if self.num_timesteps < self.next_eval:
                return True
            self.next_eval += every
            normalize = self.model.get_vec_normalize_env()
            stats = summarize(evaluate(self.env, SB3Policy(self.model, normalize), episodes))
            for k, v in stats.items():
                self.logger.record(f"eval/{k}", v)
            score = (stats["success"], stats["mean_return"])
            if score > self.best:
                self.best = score
                self.model.save(Path(run_dir) / "best_model.zip")
                normalize.save(Path(run_dir) / "best_vecnormalize.pkl")
                best_file.write_text(json.dumps(dict(stats, steps=self.num_timesteps), indent=2))
            print(f"[{self.num_timesteps:>9,d} steps] {format_stats(stats)}{' (best)' if score == self.best else ''}",
                  flush=True)
            return True

        def _on_training_end(self):
            self.env.close()

    return EvalCallback()
