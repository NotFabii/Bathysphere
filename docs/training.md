# Training

`Env` turns a `Sim` into a self-play environment, `PPO` trains one network on one or more of them. Every car is an agent:
agent `a` is car `a % n_cars` of match `a // n_cars`.

```python
import torch
from bathysphere import DefaultReward, Env, PPO, PPOConfig

MESHES = "path/to/collision_meshes"
env = Env(MESHES, n_sims=512, team_size=1)
ppo = PPO([env], PPOConfig(batch_size=8192, minibatch_size=8192))
info = ppo.train_iteration()
```

Several modes with one network: `PPO([Env(..., team_size=1, seed=1), Env(..., team_size=2, seed=2)])`. All envs need the
same observation size, which is why `DefaultObs` leaves empty slots for missing cars.

## Rewards

A reward gets the [state](simulator.md#state) at the end of the step and the goal of each match, and returns one number
per car.

```python
class MyReward:
    def __init__(self):
        self.base = DefaultReward(w_goal=10.0, w_touch=0.5)

    def __call__(self, s, goal):                     # -> [n_sims, n_cars]
        in_air = (s.on_ground < 0.5).float()
        return self.base(s, goal) + 0.3 * s.touched * in_air

env = Env(MESHES, n_sims=512, team_size=1, reward_fn=MyReward())
env.reset()
```

`goal` is 1 if blue scored and 2 if orange scored. Blue is the first half of the cars. The learner divides rewards by the
running spread of the returns, so only the ratio between them matters, not the absolute size.

To see later what your agent really learned from, return the parts separately, as a dict. The reward is their sum, and the
[log](#reading-the-log) shows how much each part weighs:

```python
class MyParts:
    def __init__(self):
        self.base = DefaultReward(w_goal=10.0, w_touch=0.5)

    def __call__(self, s, goal):
        in_air = (s.on_ground < 0.5).float()
        return {**self.base.terms(s, goal), "air_touch": 0.3 * s.touched * in_air}

env = Env(MESHES, n_sims=512, team_size=1, reward_fn=MyParts())
info = PPO([env], PPOConfig(batch_size=8192, minibatch_size=8192)).train_iteration()
print(info["reward/air_touch"], info["reward_share/air_touch"])
```

## Observations

```python
class SmallObs:
    def size(self):
        return 6 + 6 + 8

    def __call__(self, s, prev_action):              # -> [n_sims * n_cars, size]
        n, c = s.boost.shape
        half = c // 2
        side = torch.ones(1, c, 1, device=s.boost.device)
        side[:, half:] = -1.0                        # orange sees the field turned around
        flip = torch.cat((side, side, side.abs()), dim=-1) / 2300.0
        rel = (s.ball_pos[:, None] - s.car_pos) * flip
        ball_v, car_v = s.ball_vel[:, None] * flip, s.car_vel * flip
        fwd = s.car_forward * flip * 2300.0
        return torch.cat((rel, ball_v, car_v, fwd, prev_action), dim=-1).view(n * c, -1)

env = Env(MESHES, n_sims=512, team_size=1, obs_builder=SmallObs())
assert env.reset().shape == (1024, env.obs_size)
```

Show both teams the field from their own side, as here. Otherwise the network has to learn everything twice.

## Actions

An action parser has `n`, the number of actions, and turns `[n_agents]` indices into `[n_agents, 8]` controls. A lookup
table is all it takes:

```python
class DriveOnly:
    def __init__(self):
        self.table = torch.tensor([[t, s, 0, 0, 0, 0, 0, 0] for t in (-1, 0, 1) for s in (-1, 0, 1)],
                                  dtype=torch.float32, device="cuda")
        self.n = len(self.table)

    def __call__(self, idx):
        return self.table[idx]

env = Env(MESHES, n_sims=512, team_size=1, action_parser=DriveOnly())
PPO([env], PPOConfig(batch_size=8192, minibatch_size=8192)).train_iteration()
```

## Start situations

If every match starts with a kickoff, the agent only sees aerials, wall plays or saves when they happen by chance. Let a share of
the matches start in the middle of such a situation instead:

```python
from bathysphere import Starts

env = Env(MESHES, n_sims=512, team_size=1, starts=Starts(air=0.2, wall=0.1, shot=0.1))      # the other 60%: kickoffs
env.reset()
```

In `examples/train.py` it is `--starts air=0.2,wall=0.1,shot=0.1`.

| Situation | |
|---|---|
| `air` | The ball flies high through midfield, the cars come from their own half with boost |
| `wall` | The ball rolls up a side wall, the cars drive towards it |
| `shot` | One team has just shot on goal, the other one has to save it |
| `dribble` | A car carries the ball on its roof, the other team defends |
| `random` | Ball and cars anywhere on the field, some of the cars in the air |

Your own ones are a function that fills in a `Situation`, or a tensor of states, for example from replays or from `sim.state`:

```python
def far_away(s):                                     # s.ball: [n, 9], s.cars: [n, n_cars, 22], as in Sim.state
    s.ball[:, 0], s.ball[:, 1] = s.rand(-3000, 3000), s.rand(3000, 4500)
    s.place(slice(0, s.n_cars), s.rand(-3000, 3000, s.n_cars), s.rand(-4500, -3000, s.n_cars))
    s.face(s.ball_target())                          # all cars look at the ball ...
    s.drive(0, 1500)                                 # ... and are already moving

saved = env.sim.state.clone()
env = Env(MESHES, n_sims=512, team_size=1, starts=Starts(far=(0.2, far_away), replay=(0.1, saved)))
env.reset()
```

Set up blue as the active team. In every second state the roles are swapped. The states are made once when the `Env` is
created (32,768 of them, `Starts(pool=...)`) and drawn at random, which costs almost no speed. Your own states are not checked: make
sure that nothing overlaps. Matches in `tools/evaluate.py` always start with a kickoff.

## When a match ends

| | `Env` argument | For the learner |
|---|---|---|
| Goal | always | end of the game |
| Too long | `timeout_seconds=300` | end of the game, unless `bootstrap_time_limit` is on |
| Nobody touches the ball | `no_touch_seconds=0` (off) | same |

`PPOConfig(bootstrap_time_limit=True)` adds the value of the last state, because the game would have gone on. It is the
unbiased way, but with a 20 second limit the first 16 million steps learned more slowly in our test. With it, the
observation builder is also called with a few selected matches, so it must not depend on their number.

## Settings

| `PPOConfig` | Default | |
|---|---:|---|
| `batch_size` | 100,000 | Agent steps per iteration and GPU, rounded up to whole steps of all agents |
| `minibatch_size` | 12,500 | Per GPU. From about 8,192 on, larger values are hardly faster |
| `epochs` | 3 | Passes over each batch |
| `lr` | 5e-4 | Learning rate of policy and critic |
| `gamma` | 0.99 | How much the future counts. At 15 decisions per second, 0.99 looks about 7 seconds ahead |
| `gae_lambda` | 0.95 | |
| `clip` | 0.2 | |
| `ent_coef` | 0.01 | Reward for trying different actions |
| `vf_coef`, `max_grad_norm` | 1.0, 0.5 | |
| `hidden` | (256, 256, 256) | Layers of policy and critic each |
| `bootstrap_time_limit` | False | See above |
| `cuda_graphs` | True | Records the training steps as CUDA graphs. Same results, much faster |
| `use_amp` | True | BF16 on GPUs that support it |

## Speed

- **Many matches, few steps.** 8,192 or more agents use the GPU much better than 2,048. `--sims auto` in `examples/train.py`
  tries out which number is fastest on your GPU, in your own scripts `find_sims()` does. It only changes the number of
  matches, never the learning settings, and keeps at least 16 steps per match and iteration.
- **Let your own classes be recorded.** The learner records a whole rollout step as a CUDA graph, but only if it knows
  that your observations, actions and rewards allow it. Otherwise they run as normal Python code in every step, which is
  slower but always works. If your class only computes with tensors, say so:

```python
class TouchReward:
    recordable = True                                # no .item(), no Python random numbers, no counters

    def __init__(self):
        self.weight = 1.0

    def __call__(self, s, goal):
        return self.weight * s.touched

env = Env(MESHES, n_sims=512, team_size=1, reward_fn=TouchReward())
PPO([env], PPOConfig(batch_size=8192, minibatch_size=8192)).train_iteration()
```

A recording repeats the GPU work without running your Python code again. Numbers stored directly in the object, such as
`weight`, may change between steps; a new recording is made then. Values that change all the time belong in a tensor that
you overwrite in place. An `if` on anything else is decided once, during the recording.

If you change the network or its parameters from outside, create a new `PPO`, or switch `cuda_graphs` off. A new learning
rate in `ppo.opt.param_groups` is picked up by itself.

## Reading the log

`train_iteration()` returns these numbers, `examples/train.py` prints them:

| Log | Key | What to look for |
|---|---|---|
| `sps` | `sps` | Agent steps per second, all GPUs together |
| `rew` | `reward` | Mean reward per step. Not comparable between different reward functions |
| `goals`, `touches` | same | Per iteration. In self-play, goals can fall because the defence improves |
| `ent` | `entropy` | Starts at ln(number of actions), 4.5 for the default table, and falls. Close to 0: the agent stopped trying things, raise `ent_coef` |
| `clip` | `clip_frac` | Usually 0.02 to 0.2. Constantly higher: lower `lr` or `epochs` |
| `vloss` | `value_loss` | Should settle. Steady growth points to rare, huge rewards |
| `[goal 12% ...]` | `reward_share/<part>` | How much each part of the reward weighs, by size regardless of the sign. If a small helper reward dominates, the agent learns that instead of scoring |
| only in the file | `reward/<part>` | Mean of each part per step. Goals are always 0 in self-play: one side gains what the other loses |
| `old` | `old_goals_for`, `old_goals_against` | Goals for and against in matches with [older versions](#older-versions-as-opponents) |

`examples/train.py` also writes everything to `log.csv` in the output folder, one line per iteration, for Excel, pandas or
anything else. `--resume` continues the file. With `--tensorboard` (`pip install tensorboard`) you get live charts:
`tensorboard --logdir runs`. In your own scripts:

```python
from bathysphere import TrainLog

log = TrainLog("runs/mine")
for _ in range(3):
    log.write(ppo.iteration, ppo.train_iteration())
log.close()
```

Self-play numbers do not tell you whether the agent gets better. [Let checkpoints play against each
other](#is-it-getting-better) for that.

## Older versions as opponents

An agent that only meets itself can forget how to beat its former self. With a pool, a share of the matches is played
against snapshots from earlier in the training:

```python
from bathysphere import OpponentPool

env = Env(MESHES, n_sims=512, team_size=1)
ppo = PPO([env], PPOConfig(batch_size=8192, minibatch_size=8192), opponents=OpponentPool(fraction=0.2))
info = ppo.train_iteration()
print(info["old_goals_for"], info["old_goals_against"])
```

In `examples/train.py` it is `--old-opponents 0.2`. The old version controls one whole team, blue in half of these
matches. Its cars produce no training data, so with 0.2 an iteration has 10% fewer samples from the same number of
matches. The snapshots are part of the checkpoint.

## Is it getting better?

```bash
python tools/evaluate.py --meshes path/to/collision_meshes runs/default
```

plays every checkpoint in the folder (up to 8, evenly spread) against every other one and prints a rating for each. A
version rated 400 higher scores 10 of 11 goals. The first one has rating 0, and ± is the 95% range. Every goal counts like
a won game, so the numbers cannot be compared with ratings from elsewhere.

With your own observations or actions, build the players yourself:

```python
from bathysphere import elo, play

old = ppo.opponents.net
goals_new, goals_old = play(env, ppo.net, old, seconds=10)
ratings, errors = elo([[0, goals_old], [goals_new, 0]])
```

## Checkpoints

`ppo.save(path)` and `ppo.load(path)` store network, optimizer, reward scale and step count. To use only the policy:

```python
from bathysphere.ppo import ActorCritic

ppo.save("ckpt.pt")
ck = torch.load("ckpt.pt")
env = Env(MESHES, n_sims=64, team_size=1)
net = ActorCritic(env.obs_size, env.actions.n, tuple(ck["cfg"]["hidden"])).cuda()
net.load_state_dict(ck["net"])

obs = env.reset()
with torch.no_grad():
    for _ in range(100):
        action, _ = net.act(obs, deterministic=True)
        obs, reward, terminal, truncated, goal = env.step(action)
```

Your own observations and actions are not part of the file: create the `Env` with the same ones.
