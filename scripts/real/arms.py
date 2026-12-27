"""The real SO-101 arms on this Mac: ports and joint names. Needs the `lerobot` conda env, not .venv."""

import json
from pathlib import Path

from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
_CALIBRATION = Path.home() / ".cache/huggingface/lerobot/calibration"  # where LeRobot itself reads it
ARMS = {  # port, calibration file
    "leader": ("/dev/tty.usbmodem5C931314921", "teleoperators/so_leader/leader.json"),
    "follower": ("/dev/tty.usbmodem5C931524351", "robots/so_follower/follower.json"),
}


def open_bus(arm):
    """A connected, calibrated bus for "leader" or "follower". Nothing is written to the motors."""
    port, file = ARMS[arm]
    calibration = {k: MotorCalibration(**v) for k, v in json.loads((_CALIBRATION / file).read_text()).items()}
    motors = {j: Motor(i + 1, "sts3215", MotorNormMode.RANGE_0_100 if j == "gripper" else MotorNormMode.DEGREES)
              for i, j in enumerate(JOINTS)}
    bus = SerialMotorsBus(port=port, motors=motors, calibration=calibration)
    bus.connect(handshake=False)
    return bus


def read(bus):
    """Joint angles in degrees, and the gripper's opening in 0..100."""
    return bus.sync_read("Present_Position", num_retry=2)
