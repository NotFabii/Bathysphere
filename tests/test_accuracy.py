"""The simulator against recordings of the real game, see docs/accuracy.md."""
import os

import numpy as np
import pytest
import torch

from bathysphere import Sim

EVERY = 10          # ticks between the recorded positions


def play_back(meshes):
    """Starts every recording from its first tick and only feeds in the controls from there on.

    Returns the names, how many of the recorded positions the simulator is known to reach, and the distances to them."""
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "real_game.npz"))
    ends = np.cumsum(d["ticks"].astype(int))
    rows = np.cumsum(d["ticks"].astype(int) // EVERY + 1)
    distance = [None] * len(ends)
    for body in np.unique(d["body"]):
        which = np.nonzero(d["body"] == body)[0]
        n, ticks = len(which), int(d["ticks"][which].max())
        start = torch.ones(n, 87)
        start[:, :53] = torch.from_numpy(d["start"][which])
        controls = torch.zeros(ticks, n, 16)
        for k, i in enumerate(which):
            controls[:d["ticks"][i], k] = torch.from_numpy(d["controls"][ends[i] - d["ticks"][i]:ends[i]])
        controls = controls.view(ticks, n, 2, 8).cuda()
        sim = Sim(meshes, n, 2, tick_skip=1)
        sim.set_body(int(body))
        sim.set_state(start.cuda())
        columns = [0, 1, 2, 9, 10, 11, 31, 32, 33]                    # positions of the ball and both cars
        seen = [start[:, columns].cuda()]
        for t in range(ticks):
            sim.step(controls[t])
            if (t + 1) % EVERY == 0:
                sim.export()
                seen.append(sim.state[:, columns].clone())
        sim.close()
        seen = torch.stack(seen).cpu().numpy()
        for k, i in enumerate(which):
            m = d["ticks"][i] // EVERY + 1
            off = seen[:m, k] - d["positions"][rows[i] - m:rows[i]]
            distance[i] = np.linalg.norm(off.reshape(m, 3, 3), axis=2).max(1)
    return d["name"], d["agrees"], distance


def test_follows_the_real_game(meshes):
    names, agrees, distance = play_back(meshes)
    # `agrees` positions were less than 2 uu off when the recording was added. The last tenth is left out, because
    # rounding on another GPU can move the moment at which a match drifts away.
    worse = [f"{n}: {x[:int(0.9 * a)].max():.1f} uu" for n, a, x in zip(names, agrees, distance)
             if a >= 2 and x[:int(0.9 * a)].max() > 3.0]
    assert len(worse) <= len(names) // 50, worse
    second = [x[min(120 // EVERY, len(x) - 1)] for x in distance]
    assert np.median(second) < 0.4 and np.quantile(second, 0.75) < 1.5
