"""The scene for MJX: so101.env.load_model's, with collision geometry MJX can simulate fast.

MJX collides every candidate pair of geoms on every physics step and solves every resulting contact slot
whether it touches or not, and convex mesh pairs are its slowest case: the arm's 13 collision meshes, all
colliding with each other, don't even compile in reasonable time. So here:
- The arm's collision meshes are replaced by capsules fitted to them (MuJoCo fits a primitive to a geom's
  mesh when its type is changed). The visual meshes stay.
- Physics keeps only the contacts that matter: the cube with the floor, the jaw pads and the lower arm
  (not the jaw meshes, as in load_model), and the arm's capsules from the upper arm down with the floor.
  The arm doesn't collide with itself (the joint limits keep most of it apart).
- Self-collision, which rewards still charge, is checked once per control step instead, outside the
  physics, on box fits of the meshes (`check_model`): over 3000 random poses they agree with the
  mesh model 99% of the time (capsules 90%: they overlap where links meet). Arm on the floor comes from
  the physics contacts and agrees 97.5% (the capsules miss some shallow mesh corners).

Two physics presets (PHYSICS), the `physics` argument of load_model and so101.mjx.env.Env:
- "match": the CPU sim's: 2 ms steps (25 per 20 Hz control step), Euler, elliptic friction cones, the
  cube's and pads' 4 ms contact time constant. For checking the port against the CPU sim.
- "fast": for training, as GPU RL setups do (e.g. MuJoCo Playground): 5 ms steps (10 per control step),
  implicitfast (the stiff servos, ~190 rad/s, stay accurate), pyramidal cones, and contacts no stiffer
  than 2 steps can resolve (10 ms). About half the physics per control step, each step cheaper. The
  scripted pick still works in it; the CPU sim stays as it is, and a policy trained here is checked there.
"""

import mujoco
import numpy as np

from so101.env import MODEL_PATH, load_spec

FLOOR, OBJECT, PAD, ARM_FLOOR, ARM_OBJECT = 1, 2, 4, 8, 16  # contype bits; conaffinity says what each hits
FLOOR_BODIES = ("upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")  # can reach the floor
OBJECT_BODIES = ("lower_arm", "wrist", "gripper")  # can knock the cube (the jaw meshes never do: the pads)
JAW_MESHES = ("wrist_roll_follower", "moving_jaw")


def _arm_collision_geoms(spec, model):
    """Indices (in both spec.geoms and the compiled model) of the arm's collision meshes."""
    geoms = list(spec.geoms)
    assert len(geoms) == model.ngeom, "spec and model geoms out of step"
    return [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and (model.geom_contype[g] or model.geom_conaffinity[g])]


def _with_proxies(path, kind):
    """(spec, ids of the arm's collision geoms, compiled original) with those geoms fitted as `kind`."""
    spec = load_spec(path)
    original = spec.copy().compile()
    ids = _arm_collision_geoms(spec, original)
    geoms = list(spec.geoms)
    for g in ids:
        geoms[g].type = kind
    return spec, ids, original


PHYSICS = dict(
    match=dict(),
    fast=dict(timestep=0.005, integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST, cone=mujoco.mjtCone.mjCONE_PYRAMIDAL),
)


def load_model(path=MODEL_PATH, physics="match", iterations=10, ls_iterations=10):
    """MjModel for MJX (see the module docstring), with the `physics` preset (PHYSICS). Same bodies, joints,
    actuators, sites and geom ids as so101.env.load_model's; collision geometry differs, and with "fast"
    the timestep, integrator, cones and contact stiffness. `iterations` and `ls_iterations` cap the
    constraint solver per physics step (MuJoCo's defaults, 100 and 50, are far more than it needs here and
    MJX pays for the worst env in a batch)."""
    spec, ids, original = _with_proxies(path, mujoco.mjtGeom.mjGEOM_CAPSULE)
    model = spec.compile()
    body = lambda g: model.body(model.geom_bodyid[g]).name
    free_bodies = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    floor = model.geom("floor").id
    model.geom_contype[floor], model.geom_conaffinity[floor] = FLOOR, OBJECT | ARM_FLOOR
    for name in ("fixed_jaw_pad", "moving_jaw_pad"):
        model.geom_contype[model.geom(name).id] = PAD
    for g in np.flatnonzero(np.isin(model.geom_bodyid, free_bodies)):
        model.geom_contype[g], model.geom_conaffinity[g] = OBJECT, FLOOR | PAD | ARM_OBJECT
    for g in ids:
        jaw = original.mesh(original.geom_dataid[g]).name.startswith(JAW_MESHES)
        bits = (ARM_FLOOR if body(g) in FLOOR_BODIES else 0) | (ARM_OBJECT if body(g) in OBJECT_BODIES and not jaw else 0)
        model.geom_contype[g] = bits
    model.opt.iterations, model.opt.ls_iterations = iterations, ls_iterations
    preset = PHYSICS[physics]
    if "timestep" in preset:
        model.opt.timestep = preset["timestep"]
        # contact time constants under 2 steps can't be resolved (MuJoCo clamps them anyway): say so
        model.geom_solref[:, 0] = np.maximum(model.geom_solref[:, 0], 2 * model.opt.timestep)
    for k in ("integrator", "cone"):
        if k in preset:
            setattr(model.opt, k, preset[k])
    return model


def check_model(path=MODEL_PATH):
    """MjModel whose only collisions are the arm's box fits with each other, for the self-collision check
    (mjx.collision on its kinematics; parent-child pairs are filtered as usual)."""
    spec, ids, _ = _with_proxies(path, mujoco.mjtGeom.mjGEOM_BOX)
    model = spec.compile()
    model.geom_contype[:] = model.geom_conaffinity[:] = 0
    model.geom_contype[ids] = model.geom_conaffinity[ids] = 1
    return model
