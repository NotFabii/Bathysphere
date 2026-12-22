# Bathysphere

**A Rocket League simulator that runs entirely on the GPU, with a PPO learner that never leaves it.**

![One match, then hundreds: all simulated in a single batch on one GPU](docs/media/wall.gif)

*An agent trained with this repository's baseline learner for about 11 minutes (511 million steps) on one RTX 4060. Every match above is part of the
same GPU batch. Rendered with [`examples/render.py`](examples/render.py).*

Self-play reinforcement learning needs billions of steps, and physics on the CPU is usually the bottleneck. Bathysphere
puts physics, observations, rewards, policy and PPO on one CUDA stream, so no training data passes through the CPU.
One consumer GPU is enough for real multi-agent experiments.

- **Fast:** 17 million arena ticks per second in 1v1 on an RTX 4060, about 140,000 times real time.
  On an RTX 5060 Ti it runs 1.9x to 3.4x as fast as RocketGPU.
- **Trains quickly:** about 870,000 to 900,000 agent steps per second end to end on the RTX 4060, updates included.
- **Accurate:** the physics follow the real game where it is documented, including 4-wheel flip resets and all six hitboxes.
- **Hackable:** observations, actions and rewards are plain PyTorch on batched tensors. Swap any of them.

## Quick start

You need an NVIDIA GPU (RTX 20 series or newer), Python 3.10+, a CUDA build of [PyTorch](https://pytorch.org), the
CUDA Toolkit 12.x (12.8+ for RTX 50) and CMake 3.24+. On Windows also Visual Studio 2022 (C++ workload) and Ninja, on
Linux gcc or clang.

**1. Get the arena collision meshes.** They are game data and not included. Dump them from your own copy of the game with
[RLArenaCollisionDumper](https://github.com/ZealanL/RLArenaCollisionDumper); you need `collision_meshes/soccar/mesh_*.cmf`.

**2. Build and install**

```powershell
# Windows
git clone https://github.com/NotFabii/Bathysphere
cd Bathysphere
.\build.ps1 -Fmad
pip install -e .
```
```bash
# Linux
git clone https://github.com/NotFabii/Bathysphere
cd Bathysphere
./build.sh -DBSIM_FMAD=ON
pip install -e .
```

**3. Train an agent** by self-play in 1v1, 2v2 and 3v3 at once

```bash
python examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3 --batch 393216 --minibatch 32768
```

**4. Watch it**

```bash
pip install pillow
python examples/render.py --meshes path/to/collision_meshes --ckpt runs/default/ckpt_100.pt --out wall.gif
```

<details>
<summary>More build options</summary>

`-Fmad` / `-DBSIM_FMAD=ON` allows fused multiply-add. It is faster, but results are then no longer bit-identical between
builds. By default the library is built only for the GPU in your machine.

```powershell
.\build.ps1 -Arch "89;120"     # RTX 40 + RTX 50
.\build.ps1 -Arch all          # Turing to Blackwell
```
```bash
./build.sh -DCMAKE_CUDA_ARCHITECTURES="75;86;89;90;100;120"
```

The library is written to `bathysphere/lib/`.
</details>

## Use the simulator on its own

```python
import torch
from bathysphere import Sim

sim = Sim("path/to/collision_meshes", n_sims=4096, n_cars=2, tick_skip=8, body="octane")
state = sim.reset()                                  # random kickoffs

controls = torch.zeros(4096, 2, 8, device="cuda")    # throttle steer pitch yaw roll jump boost handbrake
controls[..., 0] = 1
goal = sim.step(controls)                            # [n_sims]: 0 none, 1 blue scored, 2 orange scored

state = sim.export()                                 # views into one GPU tensor, in Unreal units
state.ball_pos, state.car_pos, state.boost, state.touched, state.pads

custom = sim.state.clone()
custom[:, 2] = 500.0                                 # ball height
sim.set_state(custom)                                # write any state, optionally with mask=...
```

A match with a goal starts its next kickoff inside the same step. Cars `[0, n_cars/2)` are blue. Hitboxes: `octane`,
`dominus`, `plank`, `breakout`, `hybrid`, `merc`.

## Bring your own agent

`Env` turns the simulator into a self-play environment. Pass your own parts to replace the defaults:

```python
from bathysphere import Env, PPO, PPOConfig

def my_reward(state, goal):                          # returns [n_sims, n_cars]
    return state.touched

env = Env("path/to/collision_meshes", n_sims=4096, team_size=2, reward_fn=my_reward)
ppo = PPO([env], PPOConfig(batch_size=131_072, minibatch_size=32_768))
info = ppo.train_iteration()
```

| Part | Default |
|---|---|
| `obs_builder` | `DefaultObs`: ball, previous action, pads, self, teammates, opponents; mirrored for orange, padded to 3v3 |
| `action_parser` | `LookupTableAction`: the common 90-entry discrete action table |
| `reward_fn` | `DefaultReward`: goal, touch, speed toward the ball, ball speed toward the goal |
| Learner | PPO with separate 3 x 256 MLPs for policy and critic, GAE, return normalisation, BF16 autocast |

The defaults are a plain baseline to build on, not a tuned bot.

## Performance

Measure your own GPU with `python tools/benchmark.py --meshes path/to/collision_meshes`.

**Simulator** (random controls, `tick_skip = 8`, FMA on). One arena tick is one 120 Hz physics tick of a whole match.

| Mode | Arenas | Arena ticks/s | Agent steps/s | x real time |
|---|---:|---:|---:|---:|
| 1v1 | 8,192 | 12.94M | 3.23M | 107,831 |
| 2v2 | 8,192 | 7.82M | 3.91M | 65,155 |
| 3v3 | 8,192 | 5.40M | 4.05M | 44,996 |
| 1v1 | 16,384 | 16.94M | 4.23M | 141,147 |
| 2v2 | 16,384 | 9.34M | 4.67M | 77,812 |
| 3v3 | 16,384 | 6.34M | 4.76M | 52,853 |

**Compared with [RocketGPU](https://github.com/thecosmicskye/RocketGPU)** (CUDA), both on the same RTX 5060 Ti:

| Mode, arenas | Bathysphere | RocketGPU | Speedup |
|---|---:|---:|---:|
| 1v1, 8,192 | 16.39M ticks/s | 8.56M ticks/s | **1.9x** |
| 2v2, 8,192 | 10.54M ticks/s | 4.44M ticks/s | **2.4x** |
| 3v3, 8,192 | 8.04M ticks/s | 2.86M ticks/s | **2.8x** |
| 1v1, 16,384 | 23.64M ticks/s | 6.91M ticks/s | **3.4x** |
| 2v2, 16,384 | 13.70M ticks/s | 4.11M ticks/s | **3.3x** |

At 16,384 arenas in 3v3, RocketGPU spilled over the card's 8 GB, so that case is left out.

**Training end to end** (RTX 4060, baseline learner, 8 steps per agent and iteration, 3 epochs, minibatch 32,768):

| Mode | Agents | Training agent steps/s | Rollout | PPO update |
|---|---:|---:|---:|---:|
| 1v1 | 16,384 | 904k | 55.0 ms | 90.0 ms |
| 2v2 | 16,384 | 877k | 58.3 ms | 91.2 ms |
| 3v3 | 16,380 | 867k | 62.2 ms | 88.9 ms |

The minibatch size matters: with 16,384 the same card reaches about 520k.

## Accuracy

Bathysphere started as a CUDA port of [RocketSim](https://github.com/ZealanL/RocketSim) v2.2.1. Since then it has adopted
real-game mechanics and constants documented in RocketGPU:

- wheel contacts with the ball and other cars, so flip resets work
- wheel physics on the current tick, without RocketSim's one-tick delay
- real suspension travel, ball mass and radius, bump and extra-impulse curves, boost values, pad positions and jump torque
- all six hitboxes with their own wheels, inertia and steering curves

Difference to RocketGPU after 120 ticks (1 second), in Unreal units. A car is about 118 uu long:

| Scenario | Ball | Car |
|---|---:|---:|
| Ball bounces in a corner | 0.215 | 0.031 |
| Drive and boost | 0.000 | 0.162 |
| Powerslide | 0.000 | 0.783 |
| Front flip | 0.000 | 1.355 |
| Car hits ball | 1.755 | 0.339 |
| Flip reset on the ball (40 ticks) | 0.022 | 4.840 |
| Car bumps car | 0.000 | 7.476 |
| Demolition | 0.000 | 1.469 |

Ground contact and flip resets happened on the same tick in every scenario. The reference here is another simulator, not
a recording of the game itself.

`tools/parity` compares the physics core tick by tick with RocketSim. Because of the changes above, differences to
RocketSim are expected there. The RocketGPU comparison is not part of the repository yet.

**Not included:** Hoops, Dropshot, Snow Day, Heatseeker, match clock and overtime.

## Used for training at scale

Bathysphere is the training simulator of a private competitive agent that plays 1v1, 2v2 and 3v3 with one network. The run
started from random weights on another simulator, moved to Bathysphere at 98 billion agent steps and did the following
274 billion here, on one rented GPU at a time (RTX 5090, later H200).

![Share of goals against Necto and Nexto over 372 billion agent steps](docs/media/learning_curve.svg)

| Goals scored, 331B to 372B steps | 1v1 | 2v2 | 3v3 |
|---|---:|---:|---:|
| against Necto | 91% | 83% | 66% |
| against Nexto | 36% | 50% | 43% |

These matches were played in RocketSim, so the skills carry over to a simulator the agent did not train on. After
a mode first passed 95% against Necto it was no longer evaluated, which is why that curve ends early. The agent, its
rewards and its training setup are not part of this repository.

## How it works

Each step is one captured CUDA graph over a bit-packed structure-of-arrays state, small enough to
stay largely in the L2 cache (16,384 arenas: 7.6 MB in 1v1, 18.6 MB in 3v3).

1. **Per car:** wheel raycasts and controls, one thread per car.
2. **Fast path:** one thread per match. Ball flight and the flat parts of the arena are solved in closed form, without
   touching a mesh. Matches with difficult contacts are collected in a compact list.
3. **Slow path:** full collision handling, only for the matches on that list. Warps stay full.

A separate kernel then exports the state straight into a PyTorch tensor. The learner has preallocated rollout buffers and
reads statistics back to the CPU only a few times per iteration, never per step.

```
bathysphere/   Python package: simulator binding, environment, PPO
sim/           CUDA physics core and C interface
examples/      train.py, render.py
tools/         benchmark.py, parity harness against RocketSim
```

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Parts of `sim/core` reproduce RocketSim and RocketGPU
behaviour (MIT) and contain altered ports of Bullet routines (zlib); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Not affiliated with Psyonix or Epic Games.
