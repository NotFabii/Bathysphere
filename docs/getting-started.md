# Getting started

## What you need

| | |
|---|---|
| GPU | NVIDIA RTX 20 series or newer |
| Python | 3.10 or newer, with a CUDA build of [PyTorch](https://pytorch.org) |
| CUDA Toolkit | 12.x; 12.8 or newer for RTX 50. Only for building |
| Build tools | Only for building: CMake 3.24+. Windows: Visual Studio 2022 with the C++ workload (brings CMake and Ninja). Linux: gcc or clang |
| Arena meshes | 16 `.cmf` files, dumped from your own copy of the game |

There is no CPU mode.

## 1. Arena meshes

Dump them with [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper). The folder you pass as
`--meshes` must contain `soccar/mesh_0.cmf` to `soccar/mesh_15.cmf`.

## 2. Build and install

If the [releases](https://github.com/NotFabii/EclipseRL/releases) contain a wheel (`.whl`) for your system, download it and
install it with `pip install <file>`. It contains the simulator for all supported GPUs, so you need neither the CUDA Toolkit nor the
build tools. Clone the repository anyway for the examples and tools. Otherwise build it yourself:

```powershell
.\build.ps1 -Fmad          # Windows
pip install -e .
```
```bash
bash build.sh -DESIM_FMAD=ON  # Linux
pip install -e .
```

The library is built for the GPU in this machine. For other GPUs see "More build options" in the
[README](../README.md#quick-start).

Check that it works:

```python
from eclipse_rl import Sim

sim = Sim("path/to/collision_meshes", n_sims=16)
print(sim.view().ball_pos[0])      # the ball on the centre spot
```

## 3. Train

```bash
python examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1 --batch 131072 --minibatch 32768
```

Instead of `4096`, `--sims auto` tries out which number is fastest on your GPU.

The agent plays against itself. After about 100 iterations it touches the ball regularly, and `ent` falls from 4.5.
Checkpoints go to `runs/default/`; continue one with `--resume runs/default/ckpt_100.pt`. [Reading the
log](training.md#reading-the-log) explains the columns.

## 4. Watch it

```bash
pip install pillow
python examples/render.py --meshes path/to/collision_meshes --ckpt runs/default/ckpt_100.pt --team 1 --out wall.webp
```

This draws a 3D clip on the GPU: a goal up close, then hundreds of matches from above. It takes a few minutes. For a quick
look at single pictures use `--only 0,90,250 --out pictures`. A name ending in `.gif` works too, with fewer colors.

## 5. Play against it

`python tools/export_rlbot.py runs/default/ckpt_100.pt --out my_bot` turns a checkpoint into a bot for the real game, see
[In the real game](rlbot.md).

## Common errors

| Message | Cause |
|---|---|
| `eclipse_sim.dll not found` | The library is not built yet: run `build.ps1` or `build.sh` |
| `... is from an older version` | The code was updated but not the library: build again |
| `expected 16 meshes` | The mesh folder is incomplete, or it is not the folder above `soccar` |
| `no kernel image is available` | The library was built for another GPU: build here, or pass `-Arch` |
| `CUDA out of memory` | Lower `--sims` and `--batch` |
| `Torch not compiled with CUDA enabled` | pip installed the CPU build of PyTorch: use the command from pytorch.org |

## Coming from Bathysphere

EclipseRL is the new name of Bathysphere. Version 2.1.0 works the same way, but names changed:

| Before | Now |
|---|---|
| `import bathysphere` | `import eclipse_rl` |
| Package `bathysphere-sim` | `eclipse-rl`. Remove the old one with `pip uninstall bathysphere-sim` |
| `BATHYSPHERE_MESHES`, `BATHYSPHERE_BACKEND` | `ECLIPSE_MESHES`, `ECLIPSE_BACKEND` |
| C interface `bsim_...`, `bathysphere_sim.dll` / `libbathysphere_sim.so` | `esim_...`, `eclipse_sim.dll` / `libeclipse_sim.so` |

Checkpoints still load. Built it yourself? Delete the folder `build` and build again. The physics are closer to the real game
now, see [Accuracy](accuracy.md), so an agent may need some training to adapt.
