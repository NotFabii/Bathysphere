# In the real game

An agent trained here can play in Rocket League through [RLBot v5](https://rlbot.org), the community's framework for bots in
offline matches. The exported bot needs numpy and the `rlbot` package, but neither PyTorch nor a GPU.

```bash
python tools/export_rlbot.py runs/default/ckpt_final.pt --out my_bot --name "My Bot"
pip install -r my_bot/requirements.txt
```

Then add the folder `my_bot` in the RLBot launcher and start a match. RLBot runs `python bot.py` in that folder. If the packages are
installed for another Python, pass its path with `--python`.

| Option | |
|---|---|
| `--tick-skip 8` | How many ticks a decision lasts. Must be the value used in training |
| `--sample` | Draws actions by their probability, as in training. Default: always the best action |

The same in Python:

```python
from bathysphere import Env, PPO, PPOConfig, export_rlbot

ppo = PPO([Env("path/to/collision_meshes", n_sims=64)], PPOConfig(batch_size=1024, minibatch_size=1024))
ppo.save("ckpt.pt")
export_rlbot("ckpt.pt", "my_bot", name="My Bot")
```

## What to know

- The export is for agents with `DefaultObs` and `LookupTableAction`. With your own classes, adapt `observe()` and `act()` in
  `bathysphere/rlbot_template/agent.py`. Both have to give exactly what the agent saw in training.
- The bot drives the Octane. If you trained with another `body`, put a car with that hitbox into `loadout.toml`.
- Matches with more cars than the agent has slots for (3 per team) work: it then only sees the closest ones.
- Only standard Soccar maps, because the boost pads have to be in the usual places.

`tests/test_rlbot.py` checks that the bot sees and does the same as the agent in the simulator, and runs it against a stand-in
for the RLBot server. It has not been tested in the game itself yet.
