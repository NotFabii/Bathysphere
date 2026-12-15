# Bathysphere

A high-throughput Rocket League (Soccar) simulator that runs entirely on the GPU, plus a zero-sync GPU-native PPO
learner that keeps the whole training loop on the GPU (`simulation -> observations -> policy -> simulation`, no per-step
CPU round trips).

## Physics & accuracy

Originally built as a CUDA port of [RocketSim](https://github.com/ZealanL/RocketSim) v2.2.1 (with Bullet 3.24 contact
ordering), Bathysphere has been upgraded with real-game Rocket League physics mechanics and constants documented in
[RocketGPU](https://github.com/thecosmicskye/RocketGPU):

- **All 6 official Psyonix car hitbox presets:** `octane`, `dominus`, `plank`, `breakout`, `hybrid`, and `merc`
  (exact published + 2.5 uu collision boxes, inertia, wheel offsets/radii/rest lengths, steer & powerslide curves, spawn Z)
- **True 4-wheel flip resets on the ball** and wheel-on-car contacts (dynamic wheel raycasts against the ball & other cars,
  with real-game unit `-n` wheel-on-ball impulse)
- **Zero-lag same-tick wheel physics:** drive, brake, steer, and powerslide friction run on the current tick (eliminating
  RocketSim's 1-tick wheel delay), with real-game `14.5 uu` max suspension travel and `1/60 s` `extraPushback`
- **Real-game constants & rules:** exact ball mass (`30.000002`) & radius (`91.24999 uu`), 5-point ball–car extra-impulse
  curve, exact ground/air bump curves, real jump & same-tick flip torque (with `0.041 s` dodge-cancel gate), `33.3` boost
  consumption/spawn, `±2302` small pad coordinates, ground-only ball sleep
- **Arbitrary GPU state setting** via `Sim.set_state(state, mask=None)`

Verified directly GPU-vs-GPU against RocketGPU CUDA (`sm_120`, 120 ticks = 1 s gameplay on RTX 5060 Ti):

| Scenario (120 ticks) | Ball Pos Diff | Car Pos Diff | `on_ground` / Flip-Reset Tick Diffs |
|---|---:|---:|---:|
| `ball_corner_bounce` | **0.215 uu** | 0.031 uu | **0** |
| `car_drive_boost` | 0.000 uu | **0.162 uu** | **0** |
| `car_powerslide` | 0.000 uu | **0.783 uu** | **0** |
| `car_front_flip` | 0.000 uu | **1.355 uu** | **0** |
| `car_hits_ball` | **1.755 uu** | **0.339 uu** | **0** |
| `wheel_on_ball_reset` (4-wheel flip reset, 40 ticks) | **0.022 uu** | 4.840 uu | **0** |
| `car_car_bump` | 0.000 uu | **7.476 uu** | **0** |
| `car_car_demo` | 0.000 uu | **1.469 uu** | **0** |

All 6 car body presets (`octane` .. `merc`) match RocketGPU within `0.90–1.36 uu` position and `≤ 0.11°` rotation with
`0` ground tick diffs over 120 ticks.

**Scope:** Soccar, all 6 hitboxes, 1v1 / 2v2 / 3v3, random kickoffs, goals, and arbitrary state setting. Not included:
extra modes (Hoops/Dropshot/Snowday/Heatseeker) and match timer/overtime logic.

## Requirements

- NVIDIA GPU, Turing (RTX 20) or newer, including Ada (RTX 40) and Blackwell (RTX 50, B200).
  CUDA Toolkit 12.x; Blackwell (`sm_120`) needs CUDA ≥ 12.8
- Windows: Visual Studio 2022 with the C++ workload, CMake ≥ 3.24, Ninja. Linux: gcc/clang, CMake ≥ 3.24
- Python 3.10+ with PyTorch (CUDA build)
- **Rocket League collision meshes** (not included, they are game data): dump them from your own copy of the game with
  [RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper) (`collision_meshes/soccar/mesh_*.cmf`).

## Build

```powershell
.\build.ps1                    # Windows: builds for the local GPU (auto-detects newest CUDA 12.x)
.\build.ps1 -Fmad              # enable hardware FMA contraction (~5-10% faster)
.\build.ps1 -Arch "89;120"     # specific architectures (e.g. RTX 40 + RTX 50)
.\build.ps1 -Arch all          # Turing, Ampere, Ada, Hopper, and Blackwell
```
```bash
./build.sh                                                   # Linux: local GPU
./build.sh -DBSIM_FMAD=ON                                    # with FMA contraction
./build.sh -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90;100;120"  # all architectures
```

The library ends up in `bathysphere/lib/`. Use the repository from its folder (`pip install -e .` is not set up yet).

## Quick start

```bash
python examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3
```

This trains one network by self-play across 1v1, 2v2, and 3v3. With the default reward a fresh agent starts chasing and
hitting the ball within roughly 10–20M steps.

## Using the simulator directly

```python
import torch
from bathysphere import Sim

sim = Sim("path/to/collision_meshes", n_sims=4096, n_cars=2, tick_skip=8, body="octane")
state = sim.reset()                                  # random kickoffs
controls = torch.zeros(4096, 2, 8, device="cuda")    # throttle steer pitch yaw roll jump boost handbrake
controls[..., 0] = 1
goal = sim.step(controls)                            # [n_sims]: 0 none, 1 blue scored, 2 orange scored
state = sim.export()                                 # views into one GPU tensor, Unreal units
state.ball_pos, state.car_pos, state.car_forward, state.boost, state.touched, state.pads  # ...

sim.set_body("dominus")                              # switch preset: octane/dominus/plank/breakout/hybrid/merc
sim.reset(mask=state.ball_pos[:, 2] > 1000)          # new kickoff for selected matches

custom = sim.state.clone()
custom[:, 2] = 500.0                                 # set ball z = 500 uu
sim.set_state(custom)                                # write arbitrary states on GPU (optional mask=...)
```

A sim with a goal starts its next kickoff inside the same step. Cars `[0, n_cars/2)` are blue.

## The learner

`bathysphere/env.py` and `bathysphere/ppo.py` provide a fast, sync-free GPU baseline that you can extend or replace:

| Part | Baseline |
|---|---|
| Observation | `DefaultObs`: vectorized GPU builder (ball, previous action, pads, self, teammates, opponents; mirrored for orange; zero-padded to 3v3) |
| Actions | `LookupTableAction`: standard 90-entry discrete action table |
| Reward | `DefaultReward`: vectorized goal, touch, velocity toward ball, ball velocity toward opponent goal |
| Network | separate MLPs for policy and critic, 3 × 256 |
| PPO | zero per-step CPU syncs, pre-allocated GPU rollout buffers, fused CUDA Adam, BF16 AMP (`use_amp=True`), GAE, return normalisation |

Pass your own `obs_builder`, `action_parser`, `reward_fn`, or `body` to `Env`. They receive the `State` views and work
on batched GPU tensors.

## Architecture & performance

Bathysphere uses a **3-stage split CUDA engine captured into a single CUDA Graph per step** with a **bit-packed
L2-resident SoA state layout** (for 16,384 arenas: `7.6 MB` 1v1, `13.1 MB` 2v2, `18.6 MB` 3v3):

1. `kCarPreTickT<NC>`: 1 thread per **car** (coalesced across sims), hoisted dynamic wheel checks (~125 regs, ~1.1–1.4 KB stack).
2. `kFastStepT<NC>`: 1 thread per sim, **288 B stack / 128 regs**, closed-form zero-stack floor/air ball physics + octagonal
   mesh-free arena interior, plus warp-aggregated compaction (`__ballot_sync` + `__popc`) of contact-heavy arenas into `slowList`.
3. `kSlowStepT<NC>`: runs **only** on compacted contact-heavy arenas with 100% full warps (eliminating fast/slow warp divergence).
4. `kExportT<NC>`: direct zero-stack (`0 B`) SoA export using 2-word pad bitmasks.

### Simulator throughput (dynamic 90-action controls, `tick_skip = 8`, `-DBSIM_FMAD=ON`)

| Mode (arenas) | RTX 4060 (24 SMs, `sm_89`) | RTX 5060 Ti (36 SMs, `sm_120`) | RocketGPU CUDA on same RTX 5060 Ti | Speedup (5060 Ti) |
|---|---:|---:|---:|---:|
| `8,192` 1v1 | 13.67M ticks/s | **16.39M ticks/s** | 8.56M ticks/s | **1.91×** |
| `8,192` 2v2 | 8.36M ticks/s | **10.54M ticks/s** | 4.44M ticks/s | **2.37×** |
| `8,192` 3v3 | 5.91M ticks/s | **8.04M ticks/s** | 2.86M ticks/s | **2.81×** |
| `16,384` 1v1 | 18.50M ticks/s | **23.64M ticks/s** | 6.91M ticks/s | **3.42×** |
| `16,384` 2v2 | 10.24M ticks/s | **13.70M ticks/s** | 4.11M ticks/s | **3.34×** |
| `16,384` 3v3 | 6.67M ticks/s | **9.39M ticks/s** | 0.41M ticks/s *(8 GB VRAM spill)* | **23.15×** |
| `16,384` 55/27/18 mix | 7.40M arena-ticks/s | **8.95M arena-ticks/s** | 4.32M (`bench_cpp --fused`) | **2.07×** |

### End-to-end GPU PPO training (`RTX 4060 8 GB`, 3 × 256 actor + critic, 3 epochs, BF16 AMP, `tick_skip = 8`)

| Mode | Total throughput | Rollout (`collect`) | PPO update |
|---|---:|---:|---:|
| 1v1 (`N = 8,192`, 16,384 agents) | **564k agent-SPS** | 43.4 ms | 189.2 ms |
| 2v2 (`N = 4,096`, 16,384 agents) | **591k agent-SPS** | 42.0 ms | 180.2 ms |
| 3v3 (`N = 4,096`, 24,576 agents) | **625k agent-SPS** | 56.6 ms | 258.3 ms |

Rollout (120 Hz physics + state export + obs + reward + policy inference) takes **< 20%** of each training iteration.

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Parts of `sim/core` reproduce RocketSim / RocketGPU
real-game physics behaviour (MIT) and contain altered ports of Bullet routines (zlib). Their notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and remain in effect for those parts.
