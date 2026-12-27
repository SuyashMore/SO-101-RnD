import time
import lerobot.robots.so_follower  # registers so101_follower
from lerobot.robots.config import RobotConfig
from lerobot.robots.utils import make_robot_from_config

PORT = "/dev/tty.usbmodem5C931524351"
Cfg = RobotConfig.get_choice_class("so101_follower")
robot = make_robot_from_config(Cfg(port=PORT, id="follower"))
robot.connect(calibrate=False)
robot.bus.disable_torque()   # arm goes limp so you can move it by hand

try:
    while True:
        deg = robot.get_observation()
        try:
            raw = robot.bus.sync_read("Present_Position", normalize=False)
        except Exception:
            raw = {}
        print("\033[2J\033[H", end="")   # clear screen
        print(f"{'JOINT':<15}{'CALIBRATED':>12}{'RAW':>8}")
        for k, v in deg.items():
            if k.endswith(".pos"):
                m = k[:-4]
                print(f"{m:<15}{v:>12.1f}{raw.get(m, ''):>8}")
        print("\nCtrl+C to stop")
        time.sleep(0.1)
except KeyboardInterrupt:
    pass
finally:
    robot.disconnect()
