# Real SO-101 arms

Leader and follower driven with [LeRobot](https://github.com/huggingface/lerobot) on macOS. These use the
`lerobot` conda env (LeRobot installed from `~/robotics/lerobot`), not the sim's `.venv`.

| | Port | LeRobot type | id |
|---|---|---|---|
| Leader | `/dev/tty.usbmodem5C931314921` | `so101_leader` | `leader` |
| Follower | `/dev/tty.usbmodem5C931524351` | `so101_follower` | `follower` |

Camera: Logitech C925e on a tripod, angled down at the table, used as `top`.

## Scripts

Run from the repo root after `conda activate lerobot`.

```
python -m scripts.real.pose_check                 # compare the arms' poses (do this before teleop)
mjpython -m scripts.real.mirror --arm leader      # real arm -> sim; also --arm follower
python scripts/real/read_servos.py                # follower limp, live joint readout
python scripts/real/test_pose.py                  # MOVES the follower through a short test sequence
```

## Calibration

```
lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/tty.usbmodem5C931314921 --teleop.id=leader
lerobot-calibrate --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5C931524351 --robot.id=follower
```

Type `c` to start over, put every joint mid-travel, then sweep all but `wrist_roll`. LeRobot reads
`~/.cache/huggingface/lerobot/calibration/`; `calibration/` here is a backup copy (2026-12-27).

## Teleoperation

Fold both arms into the resting pose first. The follower goes limp when teleop stops (Ctrl+C), so lower it.

```
lerobot-teleoperate \
  --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5C931524351 --robot.id=follower \
  --robot.max_relative_target=15.0 \
  --teleop.type=so101_leader --teleop.port=/dev/tty.usbmodem5C931314921 --teleop.id=leader \
  --robot.cameras="{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --display_data=true
```

- `max_relative_target` caps how far ahead of its position the follower is commanded. 5 made it lag; 15 works well.
- Run camera commands in Apple's Terminal: the Claude app has no macOS camera permission.

## Recording demonstrations

Task: push the orange cube into a square taped on the desk. (The dataset's task text still says
"white sticker", the first target.)

```
lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5C931524351 --robot.id=follower \
  --robot.max_relative_target=15.0 \
  --robot.cameras="{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader --teleop.port=/dev/tty.usbmodem5C931314921 --teleop.id=leader \
  --display_data=true \
  --dataset.repo_id=local/push_cube \
  --dataset.single_task="Push the orange cube onto the white sticker" \
  --dataset.num_episodes=50 --dataset.push_to_hub=false
```

Keys: `n` next episode, `r` record it again, `q` quit.

## Training

ACT (ResNet-18 backbone, 100-step action chunks), batch size 32, on an NVIDIA GPU.

| Model | Episodes | Steps |
|---|---|---|
| `act_push_cube_70` | 70 | 50k |
| `act_push_cube_82_ft` | 82 (70 + 12 recovery demos) | 15k more, fine-tuned |
| `act_push_cube_101_ft` | 101 (82 + 19 from failing spots) | 15k more, fine-tuned |

When merging datasets, pass `--operation.concatenate_videos=false`. Joining the videos once broke their
timestamps and stopped training.

## Running the policy

`scripts/real/smooth_rollout.py` is `lerobot-rollout` with a low-pass filter on the follower's commands
(`SMOOTH_TAU`, seconds, default 0.15; 0 turns it off). It also cross-fades from one ACT plan into the next
(`BLEND_STEPS`, default 10; 0 turns it off). Rollout dataset names must start with `rollout_`.
Run it from the repo root:

```
python -m scripts.real.smooth_rollout \
  --strategy.type=sentry --device=mps \
  --policy.path=$HOME/robotics/models/act_push_cube_101_ft --policy.device=mps --policy.n_action_steps=30 \
  --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5C931524351 --robot.id=follower \
  --robot.max_relative_target=15.0 \
  --robot.cameras="{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --task="Push the orange cube onto the white sticker" --duration=60 --display_data=true \
  --dataset.repo_id=local/rollout_101 --dataset.single_task="Push the orange cube onto the white sticker" \
  --dataset.push_to_hub=false
```

## Troubleshooting

- "Missing motor IDs 1-6": that arm's power adapter is unplugged (USB only powers the controller board).

## Arm games

Arm Blaster drives the leader's trigger motor as a gun trigger: return spring, recoil (H in the game switches it off). The laser also rumbles the wrist-roll motor very slightly.

A runner and a shooting gallery played with the leader arm (the follower is not touched). Stop the server before teleop or recording: it holds the leader's port.

```bash
conda run -n lerobot --no-capture-output python -m scripts.real.game
```

Then open http://localhost:8790 (runner) or http://localhost:8790/shooter (shooter).
