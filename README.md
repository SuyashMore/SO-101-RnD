# SO-101 RnD

Simulation and imitation learning on the [SO-101](https://github.com/TheRobotStudio/SO-ARM100) robot arm.

**[Read the blog](https://suyashmore.github.io/SO-101-RnD/)** for progress, clips and
[what went wrong](https://suyashmore.github.io/SO-101-RnD/posts/what-went-wrong.html).

![Learned policy pushing a cube into a taped square](docs/media/act_success_1.gif)

## Quick start (sim)

```
uv venv --python 3.11 && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/mjpython -m scripts.control    # macOS: drag the red ball, the arm follows
```

## Docs

- [SIM.md](SIM.md): simulation, environments and RL training
- [REAL.md](REAL.md): real arms, recording, training and running the policy
