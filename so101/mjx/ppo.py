"""PPO in JAX for the MJX envs: a rollout of every env and the update on it are one jitted function, so
nothing leaves the device between updates.

It does what scripts/train.py's Stable-Baselines3 setup does, so results compare: an MLP policy whose
Gaussian mean is squashed into the action space (so101.policy.BoundedMeanPolicy) with a state-independent
std floored at `min_std`, a separate value MLP, VecNormalize's obs and reward scaling, GAE, clipped
surrogate, per-minibatch advantage normalisation, the `target_kl` early stop, and value bootstrapping of
episodes cut off by the time limit. What changes is the scale: thousands of envs, short rollouts.

The envs are split evenly over all of JAX's devices (jax.shard_map): every GPU there is, or on a machine
without one the CPU's cores, if scripts/train_mjx.py has had XLA expose them as devices (XLA runs a batch
of MJX envs on one core otherwise). Each device steps its envs and computes gradients on its share of the
batch; gradients, normaliser statistics and the KL early stop are averaged across devices, so the
parameters stay identical everywhere.
"""

import pickle
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jp
import numpy as np
import optax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

AXIS = "devices"


class Config(NamedTuple):
    n_envs: int = 2048  # in all, over all devices
    n_steps: int = 32  # per env per update
    batch_size: int = 8192  # minibatch, in all
    n_epochs: int = 5
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    target_kl: float = 0.02
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    min_std: float = 0.2
    hidden: tuple = (256, 256)


class RunningStats(NamedTuple):
    """Running mean and variance, as SB3's RunningMeanStd, of batches spread over the devices."""
    mean: jax.Array
    var: jax.Array
    count: jax.Array

    @classmethod
    def create(cls, shape):
        return cls(jp.zeros(shape), jp.ones(shape), jp.array(1e-4, jp.float32))

    def update(self, x):
        """Add batch `x` (this device's share; call inside shard_map, every device with an equal share)."""
        local_mean = x.mean(0)
        b_mean = jax.lax.pmean(local_mean, AXIS)
        b_var = jax.lax.pmean(x.var(0) + (local_mean - b_mean) ** 2, AXIS)
        n = x.shape[0] * jax.lax.psum(1, AXIS)
        delta, total = b_mean - self.mean, self.count + n
        m2 = self.var * self.count + b_var * n + delta**2 * self.count * n / total
        return RunningStats(self.mean + delta * n / total, m2 / total, total)


def normalize(stats, obs):
    return jp.clip((obs - stats.mean) / jp.sqrt(stats.var + 1e-8), -10.0, 10.0)


# --- networks: dicts of arrays, tanh MLPs initialised as SB3's (orthogonal; gain sqrt 2, 0.01 policy out, 1 value)

def _mlp_init(rng, sizes, out_gain):
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        rng, k = jax.random.split(rng)
        gain = out_gain if i == len(sizes) - 2 else np.sqrt(2)
        layers.append(dict(w=jax.nn.initializers.orthogonal(gain)(k, (n_in, n_out)), b=jp.zeros(n_out)))
    return layers


def _mlp(layers, x):
    for layer in layers[:-1]:
        x = jp.tanh(x @ layer["w"] + layer["b"])
    return x @ layers[-1]["w"] + layers[-1]["b"]


def init_params(rng, obs_size, action_size, hidden):
    k_pi, k_vf = jax.random.split(rng)
    return dict(pi=_mlp_init(k_pi, (obs_size, *hidden, action_size), 0.01),
                vf=_mlp_init(k_vf, (obs_size, *hidden, 1), 1.0), log_std=jp.zeros(action_size))


class Bounds(NamedTuple):
    low: jax.Array
    high: jax.Array

    @property
    def mid(self):
        return (self.high + self.low) / 2

    @property
    def half(self):
        return (self.high - self.low) / 2


def policy_mean(params, bounds, obs_n):
    return bounds.mid + bounds.half * jp.tanh(_mlp(params["pi"], obs_n))


def value(params, obs_n):
    return _mlp(params["vf"], obs_n)[..., 0]


def log_prob(mean, log_std, action):
    return jp.sum(-0.5 * ((action - mean) / jp.exp(log_std)) ** 2 - log_std - 0.5 * jp.log(2 * jp.pi), -1)


# --- training state and the update

class TrainState(NamedTuple):
    params: dict
    opt_state: optax.OptState
    obs_stats: RunningStats
    ret_stats: RunningStats
    env_state: object  # batched EnvState, split over the devices
    obs: jax.Array  # raw obs of each env now
    returns: jax.Array  # discounted return so far per env, for the reward scaling
    ep_return: jax.Array  # unscaled return so far per env, for logs
    rng: jax.Array
    steps: jax.Array  # env steps so far, all envs


# which TrainState fields are split over the devices (one row per env) and which every device has whole
_SPLIT = TrainState(params=P(), opt_state=P(), obs_stats=P(), ret_stats=P(), env_state=P(AXIS), obs=P(AXIS),
                    returns=P(AXIS), ep_return=P(AXIS), rng=P(), steps=P())


class Trainer:
    """PPO on an so101.mjx.env.Env, over all of JAX's devices. `init(rng)` -> TrainState;
    `update(ts, start_prob)` -> (TrainState, metrics): one rollout of `n_steps` per env, then the epochs on
    it. `evaluate(params, obs_stats, rng, n)` runs the deterministic policy for n episodes."""

    def __init__(self, env, config=Config(), devices=None):
        self.env, self.cfg = env, config
        self.mesh = jax.make_mesh((len(devices or jax.devices()),), (AXIS,), devices=devices)
        self.n_dev = self.mesh.size
        if config.n_envs % self.n_dev or config.batch_size % self.n_dev:
            raise ValueError(f"n_envs ({config.n_envs}) and batch_size ({config.batch_size}) must split evenly "
                             f"over the {self.n_dev} devices")
        self.local_envs = config.n_envs // self.n_dev
        self.local_batch = config.batch_size // self.n_dev
        if (self.local_envs * config.n_steps) % self.local_batch:
            raise ValueError(f"n_envs * n_steps ({config.n_envs * config.n_steps}) must be a multiple of batch_size "
                             f"({config.batch_size})")
        self.bounds = Bounds(jp.array(env.action_low), jp.array(env.action_high))
        self.optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm),
                                     optax.adam(config.learning_rate, eps=1e-5))
        sm = partial(jax.shard_map, mesh=self.mesh, check_vma=False)
        self._reset_all = jax.jit(sm(jax.vmap(env.reset), in_specs=P(AXIS), out_specs=P(AXIS)))
        self._init_stats = jax.jit(sm(lambda obs: RunningStats.create(env.obs_size).update(obs), in_specs=P(AXIS),
                                      out_specs=P()))
        self.update = jax.jit(sm(self._update, in_specs=(_SPLIT, P()), out_specs=(_SPLIT, P())))
        self._evaluate = jax.jit(sm(self._evaluate_local, in_specs=(P(), P(), P(AXIS)), out_specs=P(AXIS)))

    def init(self, rng, saved=None):
        """New TrainState; with `saved` (from `load`), its params, optimiser, normalisers and step count."""
        k_params, k_env, rng = jax.random.split(rng, 3)
        params = init_params(k_params, self.env.obs_size, self.env.action_size, self.cfg.hidden)
        keys = jax.device_put(jax.random.split(k_env, self.cfg.n_envs), NamedSharding(self.mesh, P(AXIS)))
        env_state, obs = self._reset_all(keys)
        zeros = jax.device_put(jp.zeros(self.cfg.n_envs), NamedSharding(self.mesh, P(AXIS)))
        ts = TrainState(params=params, opt_state=self.optimizer.init(params), obs_stats=self._init_stats(obs),
                        ret_stats=RunningStats.create(()), env_state=env_state, obs=obs, returns=zeros,
                        ep_return=zeros, rng=rng, steps=jp.array(0, jp.int32))
        if saved is not None:
            ts = ts._replace(params=saved["params"], opt_state=saved["opt_state"],
                             obs_stats=RunningStats(**saved["obs_stats"]), ret_stats=RunningStats(**saved["ret_stats"]),
                             steps=jp.asarray(saved["steps"]))
        whole = NamedSharding(self.mesh, P())  # every device has these whole
        return jax.tree.map(lambda spec, x: jax.device_put(x, whole) if spec == P() else x, _SPLIT, ts,
                            is_leaf=lambda x: isinstance(x, P))

    def _rollout(self, ts, rng, start_prob):
        cfg, env, n = self.cfg, self.env, self.local_envs
        params = dict(ts.params, log_std=jp.maximum(ts.params["log_std"], np.log(cfg.min_std)))
        step, reset = jax.vmap(env.step), jax.vmap(env.reset, in_axes=(0, None))

        def one(carry, _):
            env_state, obs, obs_stats, ret_stats, returns, ep_return, rng = carry
            rng, k_act, k_reset = jax.random.split(rng, 3)
            obs_n = normalize(obs_stats, obs)
            mean, v = policy_mean(params, self.bounds, obs_n), value(params, obs_n)
            action = mean + jp.exp(params["log_std"]) * jax.random.normal(k_act, mean.shape)
            env_state, next_obs, reward, terminated, truncated, info = step(
                env_state, jp.clip(action, self.bounds.low, self.bounds.high))
            done = terminated | truncated
            # reward scaling: by the std of the discounted return (VecNormalize)
            returns = returns * cfg.gamma + reward
            ret_stats = ret_stats.update(returns)
            reward_n = jp.clip(reward / jp.sqrt(ret_stats.var + 1e-8), -10.0, 10.0)
            # cut off by the time limit, not ended: bootstrap from the value of where it got to (as SB3)
            final_v = value(params, normalize(obs_stats, next_obs))
            reward_n = reward_n + cfg.gamma * final_v * (truncated & ~terminated)
            ep_return = ep_return + reward
            ep = dict(done=done, ret=ep_return, length=env_state.t, success=info["success"],
                      **{k: info[k] for k in ("grasped", "lifted") if k in info})
            new_state, new_obs = reset(jax.random.split(k_reset, n), start_prob)
            pick = lambda a, b: jp.where(done.reshape(done.shape + (1,) * (a.ndim - 1)), a, b)
            env_state = jax.tree.map(pick, new_state, env_state)
            next_obs = pick(new_obs, next_obs)
            obs_stats = obs_stats.update(next_obs)
            returns, ep_return = jp.where(done, 0.0, returns), jp.where(done, 0.0, ep_return)
            out = dict(obs_n=obs_n, action=action, logp=log_prob(mean, params["log_std"], action), value=v,
                       reward=reward_n, done=done, ep=ep)
            return (env_state, next_obs, obs_stats, ret_stats, returns, ep_return, rng), out

        carry = (ts.env_state, ts.obs, ts.obs_stats, ts.ret_stats, ts.returns, ts.ep_return, rng)
        carry, batch = jax.lax.scan(one, carry, None, cfg.n_steps)
        env_state, obs, obs_stats, ret_stats, returns, ep_return, _ = carry
        last_v = value(params, normalize(obs_stats, obs))
        ts = ts._replace(params=params, env_state=env_state, obs=obs, obs_stats=obs_stats, ret_stats=ret_stats,
                         returns=returns, ep_return=ep_return, steps=ts.steps + cfg.n_envs * cfg.n_steps)
        return ts, batch, last_v

    def _gae(self, batch, last_v):
        cfg = self.cfg

        def back(adv_next, x):
            reward, v, v_next, done = x
            nonterminal = 1.0 - done
            delta = reward + cfg.gamma * v_next * nonterminal - v
            adv = delta + cfg.gamma * cfg.gae_lambda * nonterminal * adv_next
            return adv, adv

        v_next = jp.concatenate([batch["value"][1:], last_v[None]])
        _, adv = jax.lax.scan(back, jp.zeros_like(last_v), (batch["reward"], batch["value"], v_next, batch["done"]),
                              reverse=True)
        return adv, adv + batch["value"]

    def _loss(self, params, mb):
        cfg = self.cfg
        mean = policy_mean(params, self.bounds, mb["obs_n"])
        logp = log_prob(mean, params["log_std"], mb["action"])
        ratio = jp.exp(logp - mb["logp"])
        # advantages normalised over the whole minibatch, all devices' shares of it
        adv_mean = jax.lax.pmean(mb["adv"].mean(), AXIS)
        adv_std = jp.sqrt(jax.lax.pmean(jp.mean((mb["adv"] - adv_mean) ** 2), AXIS))
        adv = (mb["adv"] - adv_mean) / (adv_std + 1e-8)
        pg = -jp.minimum(adv * ratio, adv * jp.clip(ratio, 1 - cfg.clip_range, 1 + cfg.clip_range)).mean()
        vf = jp.mean((mb["ret"] - value(params, mb["obs_n"])) ** 2)
        entropy = jp.sum(params["log_std"] + 0.5 * jp.log(2 * jp.pi * jp.e))
        loss = pg - cfg.ent_coef * entropy + cfg.vf_coef * vf
        stats = dict(policy_loss=pg, value_loss=vf, entropy=entropy,
                     clip_fraction=jp.mean(jp.abs(ratio - 1) > cfg.clip_range))
        return loss, stats

    def _update(self, ts, start_prob):
        cfg = self.cfg
        rng, k = jax.random.split(ts.rng)  # the same on every device, so it stays whole...
        k = jax.random.fold_in(k, jax.lax.axis_index(AXIS))  # ...and this differs per device
        k_rollout, k_perm = jax.random.split(k)
        ts, batch, last_v = self._rollout(ts, k_rollout, start_prob)
        adv, ret = self._gae(batch, last_v)
        data = dict(obs_n=batch["obs_n"], action=batch["action"], logp=batch["logp"], adv=adv, ret=ret)
        data = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), data)
        n = data["adv"].shape[0]
        n_mb = n // self.local_batch
        perms = jax.vmap(lambda k: jax.random.permutation(k, n))(jax.random.split(k_perm, cfg.n_epochs))
        idx = perms.reshape(cfg.n_epochs * n_mb, self.local_batch)

        def minibatch(carry, i):
            params, opt_state, go, n_updates = carry
            mb = jax.tree.map(lambda x: x[i], data)
            # SB3's early stop: past 1.5 x target_kl, skip this minibatch and the rest of the epochs
            mean = policy_mean(params, self.bounds, mb["obs_n"])
            log_ratio = log_prob(mean, params["log_std"], mb["action"]) - mb["logp"]
            kl = jax.lax.pmean(jp.mean(jp.exp(log_ratio) - 1 - log_ratio), AXIS)
            go = go & (kl <= 1.5 * cfg.target_kl)
            (_, stats), grads = jax.value_and_grad(self._loss, has_aux=True)(params, mb)
            grads = jax.lax.pmean(grads, AXIS)
            updates, new_opt = self.optimizer.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            keep = lambda new, old: jax.tree.map(lambda a, b: jp.where(go, a, b), new, old)
            carry = (keep(new_params, params), keep(new_opt, opt_state), go, n_updates + go)
            return carry, dict(jax.lax.pmean(stats, AXIS), approx_kl=kl)

        (params, opt_state, _, n_updates), stats = jax.lax.scan(
            minibatch, (ts.params, ts.opt_state, jp.array(True), jp.array(0, jp.int32)), idx)
        ts = ts._replace(params=params, opt_state=opt_state, rng=rng)

        ep = batch["ep"]
        done = ep["done"]
        n_done = jax.lax.psum(done.sum(), AXIS)
        metrics = {f"train/{k}": v.mean() for k, v in stats.items()}
        residual = jax.lax.pmean(jp.var(ret - batch["value"]), AXIS)
        explained = 1 - residual / (jax.lax.pmean(jp.var(ret), AXIS) + 1e-8)
        metrics.update({"train/n_updates": n_updates, "train/std": jp.exp(params["log_std"]).mean(),
                        "train/explained_variance": explained, "rollout/episodes": n_done})
        for k in ("ret", "length", "success", "grasped", "lifted"):
            if k in ep:
                total = jax.lax.psum(jp.sum(jp.where(done, ep[k], 0)), AXIS)
                metrics[f"rollout/ep_{k}_mean"] = total / jp.maximum(n_done, 1)
        return ts, metrics

    def evaluate(self, params, obs_stats, rng, episodes):
        """Deterministic episodes from `episodes` keys split from `rng` (rounded up to split evenly over the
        devices); per-episode arrays like so101.rl.run_episode's dict: ret, steps, success, success_step (-1
        if never), self/ground collision step counts, grasped / lifted (ever), terms (each reward term's sum)."""
        episodes = -(-episodes // self.n_dev) * self.n_dev
        keys = jax.device_put(jax.random.split(rng, episodes), NamedSharding(self.mesh, P(AXIS)))
        return self._evaluate(params, obs_stats, keys)

    def _evaluate_local(self, params, obs_stats, keys):
        env = self.env
        episodes = keys.shape[0]
        state, obs = jax.vmap(env.reset)(keys)

        def one(carry, _):
            state, obs, ep = carry
            action = jp.clip(policy_mean(params, self.bounds, normalize(obs_stats, obs)), self.bounds.low,
                             self.bounds.high)
            state, obs, reward, terminated, truncated, info = jax.vmap(env.step)(state, action)
            live = ~ep["done"]
            add = lambda total, x: total + jp.where(live, x, 0)
            new = dict(ret=add(ep["ret"], reward), steps=add(ep["steps"], 1),
                       self_collisions=add(ep["self_collisions"], info["self_collision"]),
                       ground_collisions=add(ep["ground_collisions"], info["ground_collision"]),
                       success=jp.where(live, info["success"], ep["success"]),
                       success_step=jp.where(live & info["success"] & (ep["success_step"] < 0), ep["steps"] + 1,
                                             ep["success_step"]),
                       done=ep["done"] | terminated | truncated,
                       terms={k: add(ep["terms"][k], v) for k, v in info.get("reward_terms", {}).items()})
            for k in ("grasped", "lifted"):
                if k in info:
                    new[k] = ep[k] | (live & info[k])
            return (state, obs, new), None

        _, _, _, _, _, info0 = jax.eval_shape(jax.vmap(env.step), state, jp.zeros((episodes, env.action_size)))
        zeros = lambda dtype=jp.float32: jp.zeros(episodes, dtype)
        ep = dict(ret=zeros(), steps=zeros(jp.int32), self_collisions=zeros(jp.int32),
                  ground_collisions=zeros(jp.int32), success=zeros(bool), success_step=zeros(jp.int32) - 1,
                  done=zeros(bool), terms={k: zeros() for k in info0.get("reward_terms", {})})
        for k in ("grasped", "lifted"):
            if k in info0:
                ep[k] = zeros(bool)
        (_, _, ep), _ = jax.lax.scan(one, (state, obs, ep), None, env.max_steps)
        return ep


def summarize(ep):
    """so101.rl.summarize's stats from Trainer.evaluate's arrays (numpy)."""
    ep = jax.device_get(ep)
    reached = ep["success_step"][ep["success_step"] >= 0]
    stats = dict(success=float(ep["success"].mean()), mean_return=float(ep["ret"].mean()))
    for flag in ("grasped", "lifted"):
        if flag in ep:
            stats[flag] = float(ep[flag].mean())
    stats["steps_to_success"] = float(reached.mean()) if len(reached) else float("nan")
    stats["self_collisions"] = float(ep["self_collisions"].mean())
    stats["ground_collisions"] = float(ep["ground_collisions"].mean())
    stats["mean_steps"] = float(ep["steps"].mean())
    for name in sorted(ep["terms"]):
        stats[f"reward/{name}"] = float(ep["terms"][name].mean())
    return stats


# --- saving, and the trained policy outside JAX

def save(path, ts, extra=None):
    """The policy, value net, optimiser and normaliser state (numpy, pickled): enough to resume training
    or to run the policy (MJXPolicy)."""
    keep = dict(params=ts.params, opt_state=ts.opt_state, obs_stats=ts.obs_stats._asdict(),
                ret_stats=ts.ret_stats._asdict(), steps=ts.steps)
    with open(path, "wb") as f:
        pickle.dump(dict(jax.device_get(keep), **(extra or {})), f)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


class MJXPolicy:
    """A policy trained by scripts/train_mjx.py as a plain callable obs -> action (numpy), for the CPU envs
    (so101.rl.evaluate, the viewer): normalises the obs as in training, then the deterministic action."""

    def __init__(self, saved, low, high):
        self.layers = [(np.asarray(l["w"]), np.asarray(l["b"])) for l in saved["params"]["pi"]]
        stats = saved["obs_stats"]
        self.mean, self.scale = np.asarray(stats["mean"]), np.sqrt(np.asarray(stats["var"]) + 1e-8)
        self.low, self.high = np.asarray(low), np.asarray(high)

    def __call__(self, obs):
        x = np.clip((obs - self.mean) / self.scale, -10.0, 10.0)
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w + b)
        out = x @ self.layers[-1][0] + self.layers[-1][1]
        mid, half = (self.high + self.low) / 2, (self.high - self.low) / 2
        return np.clip(mid + half * np.tanh(out), self.low, self.high).astype(np.float32)
