"""MJX (JAX) version of the sim, for training on a GPU: see README.md, "MJX".

XLA runs a batch of MJX envs on one CPU core, so before JAX starts, have it expose each core as a device:
so101.mjx.ppo splits the envs over the devices (only when training on the CPU; with a GPU, JAX uses the
GPU and these CPU devices go unused). Import this package before anything uses JAX for it to apply.
"""

import os

if "xla_force_host_platform_device_count" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                               f" --xla_force_host_platform_device_count={os.cpu_count()}").strip()
