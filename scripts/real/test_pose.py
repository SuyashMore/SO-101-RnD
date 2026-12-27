import time
import lerobot.robots.so_follower  # registers so101_follower
from lerobot.robots.config import RobotConfig
from lerobot.robots.utils import make_robot_from_config

PORT = "/dev/tty.usbmodem5C931524351"
Cfg = RobotConfig.get_choice_class("so101_follower")
robot = make_robot_from_config(Cfg(port=PORT, id="follower"))
robot.connect(calibrate=False)

def pos():
    return {k: v for k, v in robot.get_observation().items() if k.endswith(".pos")}

def move_to(target, secs=3.0, steps=60):
    start = pos()
    for i in range(1, steps + 1):
        a = i / steps
        robot.send_action({k: start[k] + (target[k] - start[k]) * a for k in target})
        time.sleep(secs / steps)

try:
    print("Start:", {k: round(v, 1) for k, v in pos().items()})
    home = {"shoulder_pan.pos": 0, "shoulder_lift.pos": 0, "elbow_flex.pos": 0,
            "wrist_flex.pos": 0, "wrist_roll.pos": 0, "gripper.pos": 50}
    move_to(home, 4)                                  # go to middle pose slowly
    time.sleep(1)
    move_to({**home, "shoulder_pan.pos": 30}, 2)      # base left
    move_to({**home, "shoulder_pan.pos": -30}, 3)     # base right
    move_to(home, 2)
    move_to({**home, "gripper.pos": 90}, 1.5)         # gripper one way
    move_to({**home, "gripper.pos": 10}, 1.5)         # gripper other way
    move_to(home, 1.5)
    print("End:", {k: round(v, 1) for k, v in pos().items()})
    input("Holding pose. Support the arm, then press Enter to release...")
finally:
    robot.disconnect()
