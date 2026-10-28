# Goals

A goal is a task for the cube env (`SO101Pick-v0`): where the target is, how far along the cube is, and
when it's done. Each goal has several rewards, so they can be compared on the same task.

```
base.py           CubeState (what the env measured this step), Goal, Reward, shared shaping helpers
<goal>/goal.py    the goal: samples the target; each step fills `goal.progress` (shared artefacts) and success
<goal>/<name>.py  one reward per file: reads `goal.progress` and the state, adds its own logic
<goal>/__init__.py  registers the rewards: Goal.rewards = dict(name=Class, ...)
```

Every goal x reward is a training task, `<goal>.<reward>`:

```
.venv/bin/python -m scripts.train --task carry.cost
```

Success belongs to the goal, not the reward: every reward is judged the same way. A reward with
`terminates = True` ends the episode on success.

## Goals

| Goal | Task | Done when | Rewards |
|---|---|---|---|
| `carry` | pick the cube up, take it to a point 5-15 cm in the air | held there still (< 5 cm/s, within 2 cm) for 10 steps | `sparse`, `dense`, `cost` |

Planned: `place` (pick it up and set it down at a spot), `pose` (move and turn it to a position and yaw).

## Carry rewards

| Reward | Per step | Ends on success |
|---|---|---|
| `sparse` | 1 at the target, else 0 | no |
| `dense` | 1 at the target, else (reach + grasped + place) / 4 | no |
| `cost` | 0 while holding, else (reach + grasped + place) / 4 - 1; minus drag and arm-on-floor costs | yes |

`reach` and `place` are closeness, 1 - tanh(5 d), of the jaws to the cube and of the grasped cube to the target.

## Design rules

- **Stages**: each one pays more than the one before can, so stopping early never pays.
- **Time pressure** needs episodes that can end early. Adding a constant to every step of a fixed-length
  episode changes nothing, but costs plus ending on success make finishing sooner better.
- **No bonus per held step when holding ends the episode**: the policy would learn to hover just short of done.
- **Penalties stay below one stage**: they shape *how* the task is done, not whether it's worth doing.
  Scale them with how bad it is (e.g. drag speed), so there's a direction to improve in.
- **Only the ratios matter**: VecNormalize rescales the reward in training.
