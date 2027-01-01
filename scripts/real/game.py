"""Two games played with the leader arm. Only the leader is opened (its trigger and wrist-roll motors are powered for haptics); the follower is untouched.

    conda run -n lerobot --no-capture-output python -m scripts.real.game

Then open http://localhost:8790 (Arm Runner) or http://localhost:8790/shooter (Arm Blaster).
Without an arm (or without lerobot) they still run on the keyboard or mouse.
"""

import argparse
import json
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scripts.real import haptics

PAGES = {"/": "game.html", "/shooter": "shooter.html"}
state = {"ok": False, "error": "connecting to the leader arm"}
wanted = (haptics.OFF, 0.0)  # what the page last asked of the trigger, and when
stop = threading.Event()
LOG = Path(__file__).resolve().parents[2] / "runs" / "arm_blaster_log.jsonl"  # the latest session only
log_file, log_lock = None, threading.Lock()


def record(entry):
    """One line of the session log: what the trigger read and was told to do, or something the game did."""
    if log_file:
        with log_lock:
            log_file.write(json.dumps({"t": round(time.monotonic(), 3), **entry}) + "\n")


def read_leader():
    """Keep `state` holding the leader's newest pose, reconnecting after a cable or power drop."""
    global state
    try:
        from scripts.real.arms import open_bus, read
    except ImportError as e:
        state = {"ok": False, "error": f"{e} (use the lerobot conda env)"}
        return
    while not stop.is_set():
        bus = None
        try:
            bus = open_bus("leader")
            bus.disable_torque()
            trigger, wrist = haptics.Trigger(bus), haptics.Wrist(bus)
            while not stop.is_set():
                pose = read(bus)
                state = {"ok": True, "pose": pose, "resting": trigger.guard.reason or wrist.guard.reason}
                want, at = wanted
                now = time.monotonic()
                trigger.update(want, now - at, now, pose["gripper"])
                wrist.update(want, now - at, now, pose["wrist_roll"])
                record({"grip": round(pose["gripper"], 1), "force": trigger.force, "goal": trigger.goal,
                        "broken": trigger.broken, "rest": trigger.guard.reason})
                time.sleep(1 / 60)
        except Exception as e:  # unplugged, unpowered or port busy: say why and retry
            state = {"ok": False, "error": " ".join(str(e).split())[:90] or type(e).__name__}
        finally:
            if bus is not None and bus.is_connected:
                try:
                    bus.disconnect()  # also turns every motor's torque off
                except Exception:
                    pass
        stop.wait(2)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/pose":
            body, kind = json.dumps(state).encode(), "application/json"
        elif self.path in PAGES:
            body, kind = Path(__file__).with_name(PAGES[self.path]).read_bytes(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        global wanted
        # Requiring JSON makes a browser refuse this from any other website.
        if self.path not in ("/haptics", "/event") or self.headers.get("Content-Type") != "application/json":
            self.send_error(404)
            return
        try:
            length = min(1000, int(self.headers.get("Content-Length", 0)))
            data = json.loads(self.rfile.read(length))
            if self.path == "/event":
                record({"event": {k: data[k] for k in list(data)[:12]}})
            else:
                wanted = (haptics.parse(data), time.monotonic())
        except (ValueError, TypeError, AttributeError):
            self.send_error(400)
            return
        self.send_response(204)
        self.end_headers()

    def log_message(self, *args):
        pass  # /pose is polled every frame


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--port", type=int, default=8790)
args = parser.parse_args()

server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
LOG.parent.mkdir(exist_ok=True)
log_file = LOG.open("w", buffering=1)
reader = threading.Thread(target=read_leader, daemon=True)
reader.start()
for sig in (signal.SIGTERM, signal.SIGHUP):  # stop like Ctrl+C, so the trigger is switched off
    signal.signal(sig, signal.default_int_handler)
print(f"Arm Runner http://localhost:{args.port}   Arm Blaster http://localhost:{args.port}/shooter   (Ctrl+C to quit)")
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    stop.set()
    reader.join(3)
