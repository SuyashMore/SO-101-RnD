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

## Recording a test set (not done yet)

Five episodes to check framing and timing before recording 50.

```
lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/tty.usbmodem5C931524351 --robot.id=follower \
  --robot.max_relative_target=15.0 \
  --robot.cameras="{top: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so101_leader --teleop.port=/dev/tty.usbmodem5C931314921 --teleop.id=leader \
  --display_data=true \
  --dataset.repo_id=local/pick_blue_test \
  --dataset.single_task="Pick up the blue object and put it in the box" \
  --dataset.num_episodes=5 --dataset.episode_time_s=30 --dataset.reset_time_s=15 \
  --dataset.push_to_hub=false
```

Keys: `n` next episode, `r` record it again, `q` quit.

## Troubleshooting

- "Missing motor IDs 1-6": that arm's power adapter is unplugged (USB only powers the controller board).
