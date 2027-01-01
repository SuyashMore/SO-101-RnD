# Development log

What was built, what went wrong and how it was dealt with, from the first sim commit to 1 January 2027.
Newest work is at the end. Each problem is marked **Fixed**, **Worked around** or **Open**.

The real-arm entries come from the working sessions. The sim and RL entries for October come from the
commit messages. Success counts on the real arm are informal, read from sampled video frames.

## Where things stand

- **Task:** push an orange cube into a square taped on the desk, using one top camera.
- **Latest model:** `act_push_cube_101_ft`, `n_action_steps=30`, `SMOOTH_TAU=0.15`, 10-step plan
  cross-fade, `max_relative_target=15`. 5 clear successes and 1 borderline on 10 fixed spots (90 s runs).
  It has not been compared with the previous model on those spots.
- **Next:** demos from the lower and near-base area, then train from scratch on everything.

## 28 October 2026: simulation and RL

Built a MuJoCo sim of the SO-101 (IK, viewer, reach and pick environments), a scripted pick and toss,
PPO training with pluggable goals and rewards, and an MJX port for GPU training.

| Problem | Cause | Resolution |
|---|---|---|
| A held cube was squeezed out of the gripper | Convex hulls of the jaw meshes | **Fixed:** flat pads on the inner jaw faces |
| Arm lurched to each new target | Stiff servos, 20 Hz targets | **Fixed:** targets ramped across each control step |
| PPO never closed the gripper | Action mean drifted to 4 on a 0 to 1 range | **Fixed:** policy mean squashed into the action space |
| PPO updates unstable, exploration collapsed | KL of 1 to 2 per update, noise fell to about 0.05 | **Fixed:** `target_kl` 0.02 and a noise floor |
| Arm could not follow its targets in cube tasks | 2 cm tip steps were too large | **Fixed:** 1 cm steps |
| MJX could not compile the scene | Full collision meshes | **Fixed:** capsule proxies |
| IK off by 2.7 mm on the GPU | float32 matrix maths runs in TF32 by default | **Fixed:** highest matmul precision (0.006 mm) |
| About 45 s recompile on every GPU step or update | State values changed type after the first call | **Fixed:** explicit dtypes |

## 27 December: bringing up the real arms

Calibrated both arms, checked all six joints against the sim, teleoperated, and mounted a Logitech C925e.

| Problem | Cause | Resolution |
|---|---|---|
| "Missing motor IDs 1-6" on both arms | Arm power not connected; USB only powers the board | **Fixed** by powering the arm |
| Old leader calibration had `wrist_flex` spanning nearly a full turn | Encoder wraparound | **Fixed** by recalibrating |
| Arms up to 130 degrees apart before first teleop | Different resting poses | **Fixed:** compare poses first (`pose_check`) |
| Follower lagged the leader | `max_relative_target=5` | **Fixed:** 15 |
| Camera gave no picture and no error | The app running the commands had no macOS camera permission | **Worked around:** camera commands run in Terminal |
| Camera view too low, mostly wall, laptop in shot | Placement | **Fixed:** higher on a tripod, angled down |

## 28 December: parts

Printed a wrist camera mount and test objects through a print service. The mount chosen replaces the fixed
jaw and needs only the servo kit screws; the other needed nuts and bolts that were not on hand.

## 31 December to 1 January: imitation learning

### Data

| Set | Episodes | Frames | Notes |
|---|---|---|---|
| Rehearsal | 5 | 2,290 | Ran the whole pipeline once |
| `push_cube_50` | 50 | 21,151 | 5 + 45 |
| `push_cube_70` | 70 | 28,001 | 50 + 20 |
| Recovery | 12 | 7,024 | Miss on purpose, then correct |
| `push_cube_82` | 82 | 35,025 | 70 + 12 |

The follower was recalibrated after the wrist part changed. The task became pushing rather than pick and place.

| Problem | Resolution |
|---|---|
| First demos were fast; follower trailed by about 40 degrees | **Fixed:** slower 12 to 18 second episodes |
| No starts above the square or towards the bottom left | **Open** |
| Merging datasets failed | **Fixed:** `lerobot-edit-dataset` needs `--new_repo_id` |

### Training

ACT (52M parameters, 100-step chunks), batch 32, bf16, on an RTX 4070 Ti SUPER. A Mac (M5) ran about
1.25 steps/s at batch 8, against about 16 on the PC.

| Model | Data | Steps | Final L1 loss |
|---|---|---|---|
| `act_push_cube_test` | 5 | 10k | 0.060 |
| `act_push_cube_70` | 70 | 50k | about 0.12 at 10k, 0.07 at 30k |
| `act_push_cube_82_ft` | 82, fine-tuned from the 50k model | 15k (44 min) | 0.055 |

| Problem | Resolution |
|---|---|
| `torchcodec` failed to load on the PC | **Worked around:** the default video decoder; speed dipped at times |
| Checkpoint copy used a wrong relative path | **Fixed** and re-run |
| A crash before the first checkpoint would lose the run | **Worked around:** `tmux`, checkpoints every 10k, which can be resumed |

### Running on the arm

| Model | Result |
|---|---|
| 5 episodes | Learned the general motion, did not aim at the cube |
| 70, 30k | First push, into the square's corner |
| 70, 40k | 3 of 7 |
| 70, 50k | 2 of 9 |
| 82, fine-tuned | 11 of 20 |

Cube spots and settings differed, so the rows are not a fair comparison.

What was tried, in order:

1. **Default (re-plan every 100 steps).** Jumps of up to about 20 degrees between plans, and 3 seconds to
   notice a miss.
2. **`n_action_steps=30` on the 5-episode model.** Did not remove the jumps (one of 36 degrees).
3. **Temporal ensembling, 0.01.** Jumps fell below 4 degrees, but on the 30k model the arm stopped 25 to
   40 degrees short of the demo pose and hovered. Positive values favour old plans, the likely cause. Off.
4. **Half speed (`--fps=15`) and re-planning every step.** Too slow and very janky.
5. **Low-pass filter** (`scripts/real/smooth_rollout.py`). On recorded commands, jumps of 11 to 28 degrees
   fell to 5 to 7, losing about 2 degrees of reach at most. **Kept.** It does not stop the arm changing
   its mind between plans.
6. **Re-planning every 50, 30 and 15 steps.** 30 works best. 15 started slowly and hovered.
7. **Recovery demos and a fine-tune.** The best model so far, though its effect alone was not isolated.
8. **Temporal ensembling, -0.1** (favours new plans). The arm stalled. The loop ran at 28.5 to 30 Hz. Off.

Filtering during recording was considered and rejected: the demos were already smooth, and it would add
lag for the person steering.

### Open failures

- The arm stalls at the square's right edge, nudging the cube without getting behind it. Most common.
- Starts just right of the square's far corner: 2 of 9, against 9 of 16 elsewhere.
- Low starts near the base are hit and miss; the arm sometimes folds onto the cube and stays.
- Once stuck, longer runs rarely recover. Reset at about 60 seconds.
- A miss is noticed up to 1 second late.

Planned: record correct demos from those spots (not the failed runs), then fine-tune again.

### Sim as a validation step (not trustworthy yet)

The aim was to score trained models in MuJoCo, without training on sim data. The camera fit matched to
about 3 pixels over the real desk background. Replaying the real demos at first put the cube in the square
in 0 to 2 of 82. After tuning, it did so in 11 of 41 fitted and 17 of 41 held-out demos, typically ending
about 8 cm from where the cube really went. **No model was scored. Open:** measure the square, the cube,
the camera height and the base position, which were all estimated. These scripts were temporary and are
not in the repo.

## 31 December to 1 January: game on the leader arm (HexaSense)

A side project with haptic triggers, now in its own repo:
[SuyashMore/hexasense](https://github.com/SuyashMore/hexasense).

| Problem | Resolution |
|---|---|
| Trigger force far too strong at first | **Fixed:** lowered, then shaped per gun |
| Motion too small to feel | **Fixed:** more force and travel for kicks only |
| Trigger kept moving after release | **Fixed:** rumble time limit, release detection averages out the shake |
| Recoil threw the trigger open and broke rapid fire | **Fixed** by shorter kicks and a release check; later changes to the kick were not all re-felt |
| Vibration cut out | **Partly fixed:** one software bug, plus protection trips on temperature (50 C) and supply voltage |
| Supply dipped to 3.7 V (normally about 5.1 V) | **Open** |

## 1 January: publishing and later sessions

- Published the [blog](https://suyashmore.github.io/SO-101-RnD/), renamed the repo to `SO-101-RnD`,
  trimmed the README and moved the sim reference to `SIM.md`.
- The failures post's diagram rendered black in a browser holding the old stylesheet. **Fixed:** versioned
  stylesheet link.

| Problem | Resolution |
|---|---|
| `lerobot-record` stopped with 0 episodes, leader reported no motors | Likely no power on the leader. **Open** until a recording succeeds |
| Empty dataset folders left by failed starts | Harmless; each attempt gets a new name |

## 1 January (evening): fix demos and third round

Recorded 21 more demos aimed at the failing spots. 19 were kept (one ran out of time, one never moved),
giving `push_cube_101` (101 episodes, 45,348 frames), fine-tuned from `act_push_cube_82_ft` for 15k steps.

| Problem | Cause | Resolution |
|---|---|---|
| Training stopped at startup with `FrameTimestampError` | Joining videos during the merge left one file with a timestamp jump (23,309 s instead of 726 s) | **Fixed:** merge with `--operation.concatenate_videos=false`, then decode frames from every episode before copying |
| Jitter about every second on the arm | The command jumps when a new 30-step plan starts (up to 22 degrees) | **Fix added, used in the 10-spot test** (jumps not re-measured on the arm): cross-fade over 10 steps in `smooth_rollout.py`. Replaying recorded frames, the largest switch jump fell from 18 to 37 degrees down to 2 to 3 |

First fixed-spot test of `act_push_cube_101_ft` (10 runs, 90 s, cross-fade on): 5 clear successes and one
borderline finish on the corner tape. Starts close to the square: 5 of 5 (counting the borderline one). Starts
lower or near the base: 1 of 5. **Open.** The old model has not been run on the same spots.

## Lessons

- "Missing motor IDs" means check motor power first.
- Rehearse the whole pipeline on 5 episodes before recording many.
- Keep the camera and square fixed; compare a training frame with a live one when results change.
- When a model misses, check its plans on demo frames before blaming the data or the settings.
- Settings (re-planning, filtering) help smoothness and reaction time. They do not fix aim or recovery.
- Record correct demos where it fails. Do not train on the failed runs.
- A sim should reproduce real demos before it is allowed to judge a model.

## Keeping this log

Add an entry under the day's date when something fails or changes: what happened, the cause if known, and
whether it is fixed, worked around or open.
