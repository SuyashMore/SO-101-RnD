"""MJX (JAX) version of the sim, for training on a GPU: see README.md, "MJX".

XLA runs a batch of MJX envs on one CPU core, so before JAX starts, have it expose each core as a device:
so101.mjx.ppo splits the envs over the devices (only when training on the CPU; with a GPU, JAX uses the
GPU and these CPU devices go unused). Import this package before anything uses JAX for it to apply; it also
sets full-precision matmuls (below).
"""

import os

import jax

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                               f" --xla_force_host_platform_device_count={os.cpu_count()}").strip()

# Full float32 matmuls. NVIDIA GPUs (Ampere on) otherwise do them in TF32, ~1e-3 relative error: the IK's
# kinematics were off by ~3 mm and the physics drifted from the CPU sim's ~50x faster than on the CPU.
jax.config.update("jax_default_matmul_precision", "highest")
