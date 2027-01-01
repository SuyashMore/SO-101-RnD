"""Force feedback on the leader's trigger: its own servo (the gripper) as a gun trigger: a light return spring,
adaptive-trigger style resistance, and movement (recoil out and back, ticking, rumble).

The page describes the pull: resistance rising from `low` to `high` up to the break point `pull`,
then `after`, optionally ticking (`pulse` per second). It is worked out here, at the motor's own rate,
so the break is felt the moment the finger reaches it.

Besides it, only the wrist-roll servo is powered (a very small rumble), only its volatile registers are written, and it goes limp
when the game page stops asking, when the motor runs warm, and when the server stops.
"""

MAX_MOTION = 750     # ceiling for the moving effects
RECOIL_BOOST = 2.0   # a recoil kick is this much stronger than rumble and ticking
MAX_FORCE = 200      # of the servo's 1000: the most a gun may add to the spring (the wall before a shot)
SNAP_FORCE, SNAP_TIME, SNAP_TRAVEL = 250, 0.05, 6.0  # the give as the shot breaks
SPRING = 70          # always on: 50 did not bring the trigger back, 60 only just
REST = 22.0          # where it returns to (0 closed, 100 open); nothing ever drives it past this
MOTION_FORCE = 280  # default; the page's - = keys change it   # enough to move the trigger under a finger, only while it is moving
MAX_MOVING = 4.0     # seconds: no rumble or ticking outlasts this, whatever the page asks
TICK = 11.0          # how far (0..100) each automatic-fire tick moves it
# Protection, tighter than the servo's own (80 C, about 2 A, overload), which stays as it was.
MAX_TEMP, COOL_TEMP = 50, 45   # degrees C: rest at the first, resume at the second
MAX_CURRENT = 100              # about 0.65 A (units of 6.5 mA), averaged over a second
MAX_EFFORT = 0.25              # share of full force, averaged over EFFORT_TIME
EFFORT_TIME = 8.0              # seconds
MIN_VOLTS, MAX_VOLTS = 42, 60  # tenths of a volt: the leader runs on 5 V
COOLDOWN = 5.0                 # seconds limp after a trip
WRIST_MAX = 4.0      # degrees either side: a small shake, never a swing
WRIST_FORCE = 380    # of 1000
LET_GO = 0.25        # s the trigger must stay open before a full pull counts as let go: a kick throws it open briefly
STALE = 0.7          # seconds without a request from the page before the trigger goes limp
OFF = {"low": 0, "high": 0, "after": 0, "pull": 5, "pulse": 0, "buzz": 0, "kick": 0, "recoil": 0, "motion": MOTION_FORCE, "snap": 0, "wrist": 0, "full": 0}


def clamp(value, lo, hi):
    return min(hi, max(lo, value))


def parse(data):
    """A page's request with every number forced into its safe range."""
    force = {k: clamp(int(data.get(k, 0)), 0, MAX_FORCE) for k in ("low", "high", "after")}
    return {**force, "pull": clamp(float(data.get("pull", 5)), 2, 20), "pulse": clamp(float(data.get("pulse", 0)), 0, 12),
            "buzz": clamp(float(data.get("buzz", 0)), 0, 7), "kick": int(data.get("kick", 0)),
            "recoil": clamp(float(data.get("recoil", 0)), 0, 24),
            "snap": int(bool(data.get("snap", 0))), "full": clamp(float(data.get("full", 0)), 0, 20),
            "wrist": clamp(float(data.get("wrist", 0)), 0, WRIST_MAX),
            "motion": clamp(int(data.get("motion", MOTION_FORCE)), 0, MAX_MOTION)}


class Guard:
    """Watches one powered servo and says why it must rest, or None. Any trip holds for COOLDOWN."""

    def __init__(self, bus, motor):
        self.bus, self.motor = bus, motor
        self.reason = None
        self.until = self.temp_at = self.current_at = 0.0
        self.last = None
        self.effort = self.current = 0.0
        self.temp = 0

    def read(self, name):
        return self.bus.read(name, self.motor, normalize=False)

    def check(self, now, force):
        """`force` is what the motor has been allowed since the last call (0 when limp)."""
        dt = 0.0 if self.last is None else min(0.5, now - self.last)
        self.last = now
        self.effort += (force / 1000 - self.effort) * min(1.0, dt / EFFORT_TIME)
        why = None
        if now - self.current_at >= 0.1:
            step = min(1.0, now - self.current_at)
            self.current_at = now
            self.current += (abs(self.read("Present_Current")) - self.current) * step
        if now - self.temp_at >= 1:
            self.temp_at = now
            self.temp = self.read("Present_Temperature")
            volts = self.read("Present_Voltage")
            if not MIN_VOLTS <= volts <= MAX_VOLTS:
                why = f"{volts / 10:.1f} V supply"
            elif self.read("Status"):
                why = "motor reports a fault"
        if self.temp >= MAX_TEMP or (self.reason == "warm" and self.temp > COOL_TEMP):
            why = "warm"
        elif self.current > MAX_CURRENT:
            why = "high current"
        elif self.effort > MAX_EFFORT:
            why = "working too hard"
        if why:
            self.reason, self.until = why, now + COOLDOWN
        elif now >= self.until:
            self.reason = None
        return self.reason


class Trigger:
    def __init__(self, bus):
        self.bus = bus
        self.limit_before = bus.read("Torque_Limit", "gripper", normalize=False)
        self.guard = Guard(bus, "gripper")
        self.on = False
        self.force = self.goal = self.kick = None
        self.kick_until = self.snap_until = self.recoil = 0.0
        self.moving_since = None
        self.home = None     # where the finger was when the trigger started moving by itself
        self.broken = False  # past the break point of the current pull
        self.edge = None     # where this pull started, or once broken, the deepest it got
        self.open_since = None

    def update(self, want, age, now, position):
        resting = self.guard.check(now, self.force or 0)
        if self.kick is not None and want["kick"] != self.kick:
            self.kick_until, self.recoil = now + (0.22 if want["motion"] > 350 else 0.15), want["recoil"]  # heavy guns push longer
        self.kick = want["kick"]
        if resting or not (want["low"] or want["high"] or want["after"]) or age > STALE:
            self.off()
            return
        was_broken = self.broken
        depth = self.travel(position, want["pull"], want["full"], now)
        ticking, buzz = self.broken and want["pulse"], want["buzz"]
        if not (ticking or buzz) or (self.broken and not was_broken):
            self.moving_since = None  # a fresh pull, or nothing asked to move
        if ticking or buzz:
            if self.moving_since is None:
                self.moving_since = now
            elif now - self.moving_since > MAX_MOVING:
                ticking = buzz = 0
        moving = now < self.kick_until or ticking or buzz
        # Between automatic-fire ticks only the spring acts. A finger still pulling brings the trigger back for
        # the next tick; with no finger the spring carries it home, and that ends the ticking.
        between_ticks = ticking and not buzz and now >= self.kick_until and not int(now * want["pulse"] * 2) % 2
        if not moving or between_ticks:
            self.home, goal = None, REST  # a return spring; the gun's own resistance is added to it
            force = SPRING + (want["after"] if self.broken else want["low"] + (want["high"] - want["low"]) * depth ** (3 if want["snap"] else 1))
        else:
            # Movement starts from where the finger was. A recoil is one push; the spring takes over after it.
            reach = (self.recoil if now < self.kick_until else TICK if ticking else buzz) + 1
            self.home = position if self.home is None else clamp(self.home, position - reach, position + reach)
            goal, force = self.home, want["motion"]
            # Full force only while pushing: between ticks the finger brings it back, and the motor gets a breather.
            if now < self.kick_until or (ticking and int(now * want["pulse"] * 2) % 2):
                force = min(MAX_MOTION, force * RECOIL_BOOST)
            elif ticking:
                force = SPRING
            if now < self.kick_until:
                goal += self.recoil
            elif ticking:
                goal += TICK if int(now * want["pulse"] * 2) % 2 else 0
            else:
                goal += buzz if int(now * 18) % 2 else -buzz
            goal = min(goal, REST)  # no overshooting the rest position
        if self.broken and not was_broken and want["snap"]:
            self.snap_until = now + SNAP_TIME
        if now < self.snap_until:  # the wall gives way: a short tug in the direction of the pull
            goal, force = position - SNAP_TRAVEL, SNAP_FORCE
        goal = round(clamp(goal, 0, 100), 1)
        force = round(force)
        if force != self.force:
            self.bus.write("Torque_Limit", "gripper", force, normalize=False)
            self.force = force
        if not self.on:  # limit and goal are set first, so it can't start with a jerk at full force
            self.bus.write("Goal_Position", "gripper", goal)
            self.bus.write("Torque_Enable", "gripper", 1, normalize=False)
            self.on, self.goal = True, None
        if goal != self.goal:
            self.bus.write("Goal_Position", "gripper", goal)
            self.goal = goal

    def travel(self, position, pull, full=0, now=0.0):
        """How far into the pull the finger is, 0..1; sets `broken` once past the break point.

        With `full`, the break is a fixed trigger reading (as the game fires), however far the finger came.
        """
        if full:
            if self.broken:
                if position <= full + 12:  # room for the ticks to move it
                    self.open_since = None
                elif self.open_since is None:
                    self.open_since = now
                elif now - self.open_since > LET_GO:
                    self.broken = False
            else:
                self.broken, self.open_since = position <= full, None
            self.edge = position
            return 0.0 if self.broken else clamp((REST - position) / (REST - full), 0, 1)
        if self.edge is None:
            self.edge = position
        if self.broken:
            self.edge = min(self.edge, position)
            if position - self.edge > max(3.6, pull * 0.5):
                self.broken, self.edge = False, position
        else:
            self.edge = min(max(self.edge, position), REST)  # the pull is counted from rest
            if self.edge - position > pull:
                self.broken, self.edge = True, position
        return 0.0 if self.broken else clamp((self.edge - position) / pull, 0, 1)

    def off(self):
        if not self.on:
            return
        self.bus.write("Torque_Enable", "gripper", 0, normalize=False)
        self.bus.write("Torque_Limit", "gripper", self.limit_before, normalize=False)
        self.on, self.force, self.goal = False, None, None


class Wrist:
    """A faint rumble on the wrist-roll servo. It is limp except while the page asks for it."""

    def __init__(self, bus):
        self.bus = bus
        self.limit_before = bus.read("Torque_Limit", "wrist_roll", normalize=False)
        self.guard = Guard(bus, "wrist_roll")
        self.on = False
        self.home = 0.0
        self.since = None

    def update(self, want, age, now, position):
        resting = self.guard.check(now, WRIST_FORCE if self.on else 0)
        size = want["wrist"]
        if not size or age > STALE:
            self.since = None
        elif self.since is None:
            self.since = now
        if resting or self.since is None or now - self.since > MAX_MOVING:
            self.off()
            return
        if not self.on:
            self.home = position
        self.home = clamp(self.home, position - WRIST_MAX - 1, position + WRIST_MAX + 1)  # turn the wrist and the centre comes along
        goal = self.home + (size if int(now * 16) % 2 else -size)
        if not self.on:  # low limit and a goal at the present position before power, so it can't jump
            self.bus.write("Torque_Limit", "wrist_roll", WRIST_FORCE, normalize=False)
            self.bus.write("Goal_Position", "wrist_roll", position)
            self.bus.write("Torque_Enable", "wrist_roll", 1, normalize=False)
            self.on = True
        self.bus.write("Goal_Position", "wrist_roll", goal)

    def off(self):
        if not self.on:
            return
        self.bus.write("Torque_Enable", "wrist_roll", 0, normalize=False)
        self.bus.write("Torque_Limit", "wrist_roll", self.limit_before, normalize=False)
        self.on = False
