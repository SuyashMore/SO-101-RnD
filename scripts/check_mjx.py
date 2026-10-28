"""Check the MJX port against the CPU sim it twins; exits 1 if any check fails. Run it after changing a
goal, reward, the IK or the scene.

  ik       the JAX IK's answers vs so101.ik's, step by step on random target paths
  step     the MJX env vs the CPU env from the same state with the same actions: every obs part
  rewards  every goal x reward twin (so101/mjx/goals.py) vs the original, on recorded scripted picks
  pick     the scripted pick in the MJX env (capsule collisions, float32), with the training physics
           (--physics, default "fast"): it should still succeed

    .venv/bin/python -m scripts.check_mjx
    .venv/bin/python -m scripts.check_mjx --only rewards --episodes 3
"""

import argparse
import sys

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from so101.env import load_model
from so101.ik import PoseIK, PositionIK
from so101.mjx import goals as G
from so101.mjx.env import Env
from so101.mjx.ik import TipIK
from so101.mjx.model import PHYSICS
from so101.pick import OBS
from so101.rl import TASKS, make_env
from scripts.scripted_pick import ScriptedPick


def check_ik(args):
    m = load_model()
    rng = np.random.default_rng(args.seed)
    ok = True
    for cls, n in ((PoseIK, 5), (PositionIK, 3)):
        cpu, twin = cls(m), TipIK(cls(m))
        reset, follow = jax.jit(twin.reset), jax.jit(twin.follow)
        worst = 0.0
        for _ in range(5):
            q0 = rng.uniform(-0.1, 0.1, 5)
            target = cpu.reset(q0[: len(cpu.joints) if n == 5 else 4])
            state, _ = reset(jp.array(q0))
            for t in range(40):
                step = rng.uniform(-1, 1, n) * np.r_[[0.03] * 3, 0.15, 0.15][:n] * (8 if t % 13 == 0 else 1)
                target = np.clip(target + step, [-0.35, -0.45, 0, -1.57, -1.57][:n], [0.48, 0.45, 0.55, 1.57, 1.57][:n])
                _, pose = cpu.follow(target)
                state, _, pose_j = follow(state, jp.array(target))
                worst = max(worst, float(np.abs(np.asarray(pose_j) - pose)[:3].max()))
                state = state._replace(q=jp.array(cpu.q, dtype=state.q.dtype))  # float32 drift isn't the question
        print(f"ik/{cls.__name__}: worst tip difference {worst * 1000:.3f} mm")
        ok &= worst < 1e-4
    return ok


def check_step(args):
    ok = True
    for task in ("reach", "carry.cost"):
        env, cpu = Env(task), make_env(task)
        cpu.reset(seed=0)
        state, obs = jax.jit(env.reset)(jax.random.PRNGKey(args.seed))
        u = cpu.unwrapped  # put the CPU env in the MJX env's reset state
        u.data.qpos[:], u.data.qvel[:] = np.asarray(state.data.qpos), 0
        if env.pick:
            u.goal.target = np.asarray(state.goal.target)
        else:
            u._target = np.asarray(state.goal.target)
        mujoco.mj_forward(u.model, u.data)
        u._ctrl_from = None
        cpu.pose = cpu.solver.reset(u.data.qpos[cpu._solver_qpos])
        parts = dict(OBS, pose=slice(-5, None)) if env.pick else dict(all=slice(None))
        step = jax.jit(env.step)
        rng, worst = np.random.default_rng(args.seed), {}
        for _ in range(15):
            a = rng.uniform(cpu.action_space.low, cpu.action_space.high).astype(np.float32)
            o_cpu, *_ = cpu.step(a)
            state, obs, *_ = step(state, jp.array(a))
            for k, sl in parts.items():
                worst[k] = max(worst.get(k, 0.0), float(np.abs(np.asarray(obs)[sl] - o_cpu[sl]).max()))
        cpu.close()
        print(f"step/{task}: worst obs difference over 15 steps {max(worst.values()):.5f} "
              f"(worst part {max(worst, key=worst.get)})")
        ok &= max(worst.values()) < 0.01
    return ok


def check_rewards(args):
    """Feed the CPU env's per-step measurements through each twin, compare reward and success."""
    ok = True
    for task in [t for t in TASKS if t != "reach"]:
        env = make_env(task)
        u = env.unwrapped
        reset, update, reward_fn = G.twins(u.goal, u.reward)
        update, reward_fn = jax.jit(update, static_argnums=0), jax.jit(reward_fn, static_argnums=(0, 1))
        policy, worst, n = ScriptedPick(max_move=TASKS[task].max_move), 0.0, 0
        for ep in range(args.episodes):
            env.reset(seed=args.seed + ep)
            policy.reset()
            g = G._new(jp.array(u.goal.target))
            obs, done = np.r_[u._get_obs(), env.pose], False
            while not done:
                obs, r, terminated, truncated, info = env.step(policy(obs))
                done = terminated or truncated
                s = u._cube_state()
                s = G.CubeState(grasp=s.grasp, cube=s.cube, cube_mat=s.cube_mat, cube_velocity=s.cube_velocity,
                                fixed_hit=s.jaw_contacts[0], moving_hit=s.jaw_contacts[1], cube_on_floor=s.cube_on_floor,
                                arm_on_floor=s.arm_on_floor, pointing_down=s.pointing_down,
                                self_collision=s.self_collision, jaw_gap=s.jaw_gap)
                s = jax.tree.map(jp.asarray, s)
                g, progress = update(u.goal, g, s)
                g, r_j, _ = reward_fn(u.reward, u.goal, g, progress, s)
                worst = max(worst, abs(float(r_j) - r))
                ok &= bool(g.success) == bool(info["success"])
                n += 1
        env.close()
        print(f"rewards/{task}: worst reward difference {worst:.2e} over {n} steps, success agrees: {ok}")
        ok &= worst < 1e-4
    return ok


def check_pick(args):
    env = Env("carry.cost", physics=args.physics)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    policy, wins, steps = ScriptedPick(max_move=TASKS["carry.cost"].max_move), 0, []
    for ep in range(args.episodes):
        state, obs = reset(jax.random.PRNGKey(args.seed + ep))
        policy.reset()
        while True:
            state, obs, _, terminated, truncated, info = step(state, jp.array(policy(np.asarray(obs, dtype=float))))
            if terminated or truncated:
                break
        wins += bool(info["success"])
        steps.append(int(state.t))
    print(f"pick: scripted pick in MJX ({args.physics} physics) {wins}/{args.episodes}, {np.mean(steps):.0f} steps on average "
          f"(CPU: 100%, ~110)")
    return wins >= 0.9 * args.episodes


CHECKS = dict(ik=check_ik, step=check_step, rewards=check_rewards, pick=check_pick)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--only", choices=CHECKS, action="append", help="run just these checks")
    p.add_argument("--episodes", type=int, default=10, help="episodes for the rewards and pick checks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--physics", choices=PHYSICS, default="fast",
                   help="physics preset for the pick check (the others compare with the CPU sim, so use \"match\")")
    args = p.parse_args()
    failed = [name for name in args.only or CHECKS if not CHECKS[name](args)]
    print("all checks passed" if not failed else f"FAILED: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
