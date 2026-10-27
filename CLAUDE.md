# Q-07

MuJoCo sim of the SO-101 arm. Layout and commands are in README.md.

- Run scripts as modules from the repo root, e.g. `.venv/bin/mjpython -m scripts.control`.
- The live viewer (`launch_passive`) needs `mjpython` on macOS; `--sliders` uses plain `python`.
- In viewer loops, hold `viewer.lock()` only to read/write `data`; IK, `set_texts` and anything slow go outside it,
  or the UI thread can't handle the mouse and the window freezes.
- `so101/model/so101_new_calib.xml` and `assets/` are upstream files; don't edit them, put changes in a scene file.
