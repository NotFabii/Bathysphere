# Simulator

`Sim` is a batch of independent soccar matches on one GPU. All inputs and outputs are PyTorch tensors on that GPU.

```python
import torch
from bathysphere import Sim

sim = Sim("path/to/collision_meshes", n_sims=1024, n_cars=4, tick_skip=8, seed=0, body="octane")
```

| Argument | Meaning |
|---|---|
| `n_cars` | 2, 4 or 6 for 1v1, 2v2, 3v3. The first half is blue and attacks +y |
| `tick_skip` | Physics ticks per step, at 120 per second. 8 means 15 decisions per second |
| `seed` | Seed of the random kickoffs. Give every `Sim` its own |
| `body` | `octane`, `dominus`, `plank`, `breakout`, `hybrid` or `merc`, for all cars |

## State

`sim.view()` returns named views into one tensor, `sim.state` with shape `[n_sims, 9 + 22 * n_cars + 34]`. Units are
Unreal units, seconds and radians.

| Field | Shape | Columns in `sim.state` |
|---|---|---|
| `ball_pos`, `ball_vel`, `ball_ang` | `[N, 3]` each | 0 to 8 |
| `car_pos`, `car_vel`, `car_ang` | `[N, C, 3]` each | car + 0 to 8 |
| `car_forward`, `car_up` | `[N, C, 3]` each | car + 9 to 14 |
| `boost` (0 to 100) | `[N, C]` | car + 15 |
| `on_ground`, `has_flip`, `is_demoed` | `[N, C]` | car + 16, 17, 18 |
| `team` (0 blue, 1 orange) | `[N, C]` | car + 19 |
| `touched` (the ball, during the last step) | `[N, C]` | car + 20 |
| `supersonic` | `[N, C]` | car + 21 |
| `pads` (1 = available) | `[N, 34]` | last 34, order in `bathysphere.sim.PAD_POSITIONS` |

Car `c` starts at column `9 + 22 * c`.

**The tensors are reused.** The next step overwrites them, so `clone()` what you want to keep.

## Steps

Controls are `[n_sims, n_cars, 8]`: throttle, steer, pitch, yaw, roll from -1 to 1, then jump, boost, handbrake, pressed
above 0.5. They stay fixed for the whole step.

```python
controls = torch.zeros(1024, 4, 8, device="cuda")
controls[..., 0] = 1.0

goal, done = sim.transition(controls, max_ticks=300 * 120, no_touch_ticks=30 * 120)
last, now = sim.final_view(), sim.view()
```

| | `transition()` | `step()` |
|---|---|---|
| Meant for | training | plain simulation |
| Returns | `goal`, `done` | `goal` |
| State | `final_view()` and `view()` are up to date | call `export()` first |
| After a goal | match stands still until the step ends, then a new kickoff | new kickoff at once, the step goes on |
| Time limits | `max_ticks`, `no_touch_ticks`, 0 = off | none |

`goal` is 0, 1 (blue scored) or 2 (orange scored). `done` is 0, 1 (goal) or 2 (time limit). The time counters of a match
start again with every kickoff, `reset()` and `set_state()`.

## Resets and your own situations

```python
sim.reset()                                          # new kickoff everywhere
some = torch.rand(1024, device="cuda") < 0.1
sim.reset(some)                                      # only in these matches

s = sim.state.clone()
s[:, 0:3] = torch.tensor([0.0, 3000.0, 900.0])       # ball in the air in front of the orange goal
s[:, 3:9] = 0.0
s[:, 9 + 15] = 100.0                                 # full boost for car 0
sim.set_state(s, some)
```

`set_state` can only restore what the state contains. Cars in the air count as "has not jumped", or as "flip used" if
`has_flip` is 0. A pad that is 0 gets its full waiting time (10 s for big pads, 4 s for small ones).

## Ball prediction

```python
path = sim.predict_ball(n_steps=60)                  # [1024, 61, 9]: position, velocity, spin
landing = path[:, :, 2].argmin(dim=1)                # step with the lowest ball
```

The ball flies through the real arena, but ignores cars. Entry `k` is `k * tick_skip` ticks ahead and entry 0 is the last
exported state. It stops moving after a goal. The tests compare 60 steps with the real simulation: less than 2 uu apart.
Every predicted tick costs time, so predict only as far as you need.

## Speed

- More matches per batch are faster per match, until the state no longer fits the L2 cache of the GPU.
- Do not call `.item()`, `.any()` or `print` on a tensor in every step: the CPU then waits for the GPU each time.
- Pass a `controls` tensor of the right shape. The first `step()` or `transition()` records a CUDA graph and is slower;
  changing the time limits or the body records it again.

## Same start, same result

Two runs with the same seed, controls and calls give bit-identical states on the same GPU and build. Different GPU models,
compilers or build options (`-Fmad`) round differently, and matches drift apart after a while.

## C interface

Other languages can use the library directly, see
[`sim/capi/bathysphere_sim.h`](../sim/capi/bathysphere_sim.h). All buffers are CUDA device pointers. Functions return 0 on
success; `bsim_last_error()` has the reason otherwise.
