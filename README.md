# Bathysphere

A Rocket League simulator that runs entirely on the GPU, plus a minimal PPO learner that keeps the whole training
loop there too (simulation → observations → policy → simulation, no CPU round trips).

The simulator is a CUDA re-implementation of [RocketSim](https://github.com/ZealanL/RocketSim) v2.2.1. It
reproduces RocketSim's physics, including Bullet's contact ordering, so the results match RocketSim almost bit for bit:

| Parity vs. RocketSim v2.2.1 (CPU path of the same kernel code) | Result |
|---|---|
| Test classes × horizons (1 / 8 / 30 / 120 ticks) | **39 / 39** within tolerance |
| Events (jumps, flips, landings, touches, goals) on the same tick (±1) | **57 / 57** |
| Ball, 40 random throws × 600 ticks: largest position error | **0.035 uu** (≈ 0.35 mm) |
| GPU vs. CPU path | bit-identical without FMA (default build) |

You can reproduce this yourself with `tools/parity` (see below). Accuracy here means agreement with RocketSim.
Wherever RocketSim differs from the real game, Bathysphere differs in the same way.

**Scope:** Soccar, Octane hitbox, 1v1 / 2v2 / 3v3, kickoffs and goals. Not included: other arenas and hitboxes,
arbitrary state setting (only random kickoffs), the rest of the game logic (no timer or overtime). Wheels only
collide with the arena; they cannot rest on the ball or other cars, a rare case that RocketSim does allow.

## Requirements

- NVIDIA GPU, Turing (RTX 20) or newer, including Ada (RTX 40) and Blackwell (RTX 50, B200).
  CUDA Toolkit 12.x; Blackwell needs CUDA ≥ 12.8
- Windows: Visual Studio 2022 with the C++ workload, CMake ≥ 3.24, Ninja. Linux: gcc/clang, CMake ≥ 3.24
- Python 3.10+ with PyTorch (CUDA build)
- **Rocket League collision meshes** (not included, they are game data): dump them from your own copy of the game with
  [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper). This is the same folder RocketSim
  uses (`collision_meshes/soccar/mesh_*.cmf`).

## Build

```powershell
.\build.ps1             # Windows: builds for the GPU in this machine (~3 min)
.\build.ps1 -Arch all   # a library for Turing, Ampere, Ada, Hopper and Blackwell (~15 min)
```
```bash
./build.sh                                                   # Linux: GPU in this machine
./build.sh -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90;100;120"  # all of the above
```

The library ends up in `bathysphere/lib/`. Use the repository from its folder (`pip install -e .` is not set up yet).

## Quick start

```bash
python examples/train.py --meshes path/to/collision_meshes --sims 2048 --modes 1,2,3
```

This trains one network by self-play in all three modes. With the default reward a fresh agent starts chasing and
hitting the ball within roughly 10–20M steps.

## Using the simulator directly

```python
import torch
from bathysphere import Sim

sim = Sim("path/to/collision_meshes", n_sims=4096, n_cars=2, tick_skip=8)
state = sim.reset()                                  # random kickoffs
controls = torch.zeros(4096, 2, 8, device="cuda")    # throttle steer pitch yaw roll jump boost handbrake
controls[..., 0] = 1
goal = sim.step(controls)                            # [n_sims]: 0 none, 1 blue scored, 2 orange scored
state = sim.export()                                 # views into one GPU tensor, Unreal units
state.ball_pos, state.car_pos, state.car_forward, state.boost, state.touched, state.pads  # ...
sim.reset(mask=state.ball_pos[:, 2] > 1000)          # new kickoff for selected matches
```

A sim with a goal starts its next kickoff inside the same step. Cars `[0, n_cars/2)` are blue.

## The learner

`bathysphere/env.py` and `bathysphere/ppo.py` are a deliberately plain baseline that you are expected to replace:

| Part | Baseline |
|---|---|
| Observation | `DefaultObs`: ball, previous action, pads, self, teammates, opponents; mirrored for orange; zero-padded to 3v3 |
| Actions | `LookupTableAction`: the usual 90-entry table |
| Reward | `DefaultReward`: goal, touch, velocity toward the ball, ball velocity toward the opponent goal |
| Network | separate MLPs for policy and critic, 3 × 256 |
| PPO | GAE, clipped objective, return normalisation; see `PPOConfig` |

Pass your own `obs_builder`, `action_parser` or `reward_fn` to `Env`. They receive the `State` views and work on
batched GPU tensors.

## Performance

On an RTX 4060 (8 GB), tick skip 8:

- simulator alone, 1v1, 4096 matches: ~1.2M match steps/s = ~2.3M agent steps/s (physics + state export)
- `examples/train.py`, baseline network: ~220–350k agent steps/s

Two kernel layouts are built in and give identical bits: one thread per match, or one thread per car plus one per
match, captured as a CUDA graph. The library picks one by match count; `BSIM_KERNEL=mono|graph` overrides it.

## Parity harness

```powershell
tools\parity\run.ps1 -Meshes path\to\collision_meshes     # needs pandas + numpy
```

The harness downloads RocketSim v2.2.1, runs 94 scenarios tick by tick in both simulators and writes a report to
`tools/parity/results/`. It runs on the CPU only.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Parts of `sim/core` reproduce RocketSim (MIT)
and contain altered ports of Bullet routines (zlib). Their notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and remain in effect for those parts.
