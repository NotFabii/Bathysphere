"""Turns a checkpoint into a bot for the real game (RLBot v5)."""
from __future__ import annotations

import json
import os
import re
import shutil

import torch

from .env import DefaultObs, LookupTableAction
from .sim import PAD_POSITIONS

TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rlbot_template")


def export_rlbot(checkpoint: str, folder: str, name: str = "Bathysphere", tick_skip: int = 8,
                 deterministic: bool = True, python: str = "python") -> str:
    """Writes a folder that RLBot can load as a bot. The bot needs numpy and rlbot, but neither PyTorch nor a GPU.

    For agents trained with DefaultObs and LookupTableAction. tick_skip has to be the one used in training.
    deterministic: always take the best action instead of drawing one by its probability.
    """
    import numpy as np

    net = torch.load(checkpoint, map_location="cpu")["net"]
    layers = sorted({int(k.split(".")[1]) for k in net if k.startswith("policy.")})
    weights = [net[f"policy.{i}.weight"].float().numpy() for i in layers]
    table = LookupTableAction("cpu").table.numpy()
    n_obs, n_actions = weights[0].shape[1], weights[-1].shape[0]
    team = next((t for t in range(1, 33) if DefaultObs(t, "cpu").size() == n_obs), None)
    if team is None or n_actions != len(table):
        raise ValueError(f"{checkpoint} was not trained with DefaultObs and LookupTableAction ({n_obs} inputs, {n_actions} "
                         "actions). Copy bathysphere/rlbot_template and adapt agent.py to your own classes.")
    os.makedirs(folder, exist_ok=True)
    for f in ("agent.py", "bot.py", "loadout.toml", "requirements.txt"):
        shutil.copyfile(os.path.join(TEMPLATE, f), os.path.join(folder, f))
    arrays = {f"weight{i}": w for i, w in enumerate(weights)}
    arrays.update({f"bias{i}": net[f"policy.{k}.bias"].float().numpy() for i, k in enumerate(layers)})
    np.savez(os.path.join(folder, "policy.npz"), actions=table, pads=PAD_POSITIONS.numpy(), **arrays)
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "bot"
    agent_id = f"bathysphere/{slug}"
    info = {"agent_id": agent_id, "layers": len(layers), "max_team_size": team, "tick_skip": tick_skip,
            "deterministic": deterministic}
    with open(os.path.join(folder, "agent.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    quote = lambda s: json.dumps(s, ensure_ascii=False)             # noqa: E731  (valid as a TOML string, too)
    with open(os.path.join(folder, "bot.toml"), "w", encoding="utf-8") as f:
        f.write(f'''[settings]
agent_id = {quote(agent_id)}
name = {quote(name)}
loadout_file = "loadout.toml"
run_command = {quote(python + " bot.py")}
run_command_linux = {quote((python if python != "python" else "python3") + " bot.py")}

[details]
description = "Trained with Bathysphere"
fun_fact = ""
source_link = ""
developer = ""
language = "python"
tags = ["1v1", "teamplay"]
''')
    return folder
