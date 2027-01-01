# SO-101 RnD

MuJoCo sim of the SO-101 arm. Layout and commands are in SIM.md.

- Run scripts as modules from the repo root, e.g. `.venv/bin/mjpython -m scripts.control`.
- The live viewer (`launch_passive`) needs `mjpython` on macOS; `--sliders` uses plain `python`.
- In viewer loops, hold `viewer.lock()` only to read/write `data`; IK, `set_texts` and anything slow go outside it,
  or the UI thread can't handle the mouse and the window freezes.
- `so101/model/so101_new_calib.xml` and `assets/` are upstream files; don't edit them, put changes in a scene file
  (or in `so101.env.load_model`, for changes inside the arm's bodies, which MJCF can't reach from another file).
- Load scenes with `so101.env.load_model`, not `MjModel.from_xml_path`: it adds the gripper pads that grasping needs.
- Real-arm scripts (`scripts/real/`) run in the `lerobot` conda env, not `.venv`; see REAL.md.
