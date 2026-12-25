"""Older versions of the agent: as training opponents (OpponentPool) and as a yardstick (play, elo)."""
from __future__ import annotations

import copy
import math
import random

import torch


def split_teams(n_sims: int, n_cars: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Agent indices of two players that meet in every match: A is blue in the first half of the matches, orange in
    the second, so neither side of the field gives an advantage."""
    agents = torch.arange(n_sims * n_cars, device=device).view(n_sims, n_cars)
    first = torch.arange(n_sims, device=device)[:, None] < (n_sims + 1) // 2
    blue = torch.arange(n_cars, device=device)[None, :] < n_cars // 2
    is_a = first == blue
    return agents[is_a], agents[~is_a]


def goals_of_first(goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Goals of player A and player B in one step of matches arranged by split_teams()."""
    half = (goal.shape[0] + 1) // 2
    a = (goal[:half] == 1).sum() + (goal[half:] == 2).sum()
    return a, (goal > 0).sum() - a


class OpponentPool:
    """Lets the agent play some of its matches against older versions of itself.

    fraction: share of the matches against old versions. The old version's cars do not produce training data.
    save_every: iterations between two snapshots. swap_every: iterations until another snapshot is drawn at random.
    size: most snapshots kept on the GPU. When it is full every second one is dropped and save_every doubles, so the
    snapshots always cover the whole training evenly.
    """

    def __init__(self, fraction: float = 0.2, save_every: int = 100, swap_every: int = 50, size: int = 32, seed: int = 0):
        if not 0.0 < fraction < 1.0:
            raise ValueError("fraction must be between 0 and 1")
        if min(save_every, swap_every) < 1 or size < 2:
            raise ValueError("save_every and swap_every must be >= 1, size >= 2")
        self.fraction, self.save_every, self.swap_every, self.size = fraction, save_every, swap_every, size
        self.snapshots: list[tuple[int, dict]] = []      # (iteration, weights)
        self.net = None                                  # plays the opponent
        self.current = 0                                 # iteration its weights are from
        self._random = random.Random(seed)

    def n_matches(self, n_sims: int) -> int:
        """Matches of an env with n_sims matches that are played against old versions."""
        return min(n_sims - 1, max(1, round(self.fraction * n_sims)))

    def start(self, net: torch.nn.Module, iteration: int, rank: int = 0):
        """Called by PPO: begins a new history with the current network."""
        self.net = copy.deepcopy(net).requires_grad_(False)
        self._random.seed(self._random.random() + rank)  # another opponent on every GPU
        self.snapshots = []
        self._add(net, iteration)
        self._draw()

    def update(self, net: torch.nn.Module, iteration: int):
        """Called by PPO after every iteration."""
        if iteration % self.save_every == 0:
            self._add(net, iteration)
        if iteration % self.swap_every == 0:
            self._draw()

    def _add(self, net, iteration):
        if len(self.snapshots) >= self.size:
            self.snapshots = self.snapshots[::2]
            self.save_every *= 2
        self.snapshots.append((iteration, {k: v.detach().clone() for k, v in net.state_dict().items()}))

    def _draw(self):
        self.current, weights = self._random.choice(self.snapshots)
        self.net.load_state_dict(weights)

    def state_dict(self) -> dict:
        return {"snapshots": self.snapshots, "save_every": self.save_every}

    def load_state_dict(self, state: dict):
        device = next(self.net.parameters()).device
        self.snapshots = [(i, {k: v.to(device) for k, v in w.items()}) for i, w in state["snapshots"]]
        self.save_every = state["save_every"]
        self._draw()


@torch.no_grad()
def play(env, a, b, seconds: float = 120.0) -> tuple[int, int]:
    """Player a against player b in all matches of env, for `seconds` of game time per match. Returns their goals.

    A player is anything with act(obs) -> (actions, ...), such as ActorCritic.
    """
    ia, ib = split_teams(env.n_sims, env.n_cars, env.device)
    actions = torch.zeros(env.n_agents, dtype=torch.long, device=env.device)
    goals_a = goals_b = torch.zeros((), dtype=torch.int64, device=env.device)
    obs = env.reset()
    for _ in range(max(1, round(seconds * 120 / env.sim.tick_skip))):
        actions[ia] = a.act(obs[ia])[0]
        actions[ib] = b.act(obs[ib])[0]
        obs, _, _, _, goal = env.step(actions)
        ga, gb = goals_of_first(goal)
        goals_a, goals_b = goals_a + ga, goals_b + gb
    return int(goals_a), int(goals_b)


def elo(goals: list[list[int]]) -> tuple[list[float], list[float]]:
    """Ratings from goals, goals[i][j] = goals of player i against player j. Returns ratings and standard errors.

    Player 0 has rating 0. A player rated 400 higher scores 10 of 11 goals. Every goal counts like one won game, so the
    numbers are not comparable with ratings from other sources. Every pairing that was played gets half an extra goal on
    both sides, which keeps a player who never conceded at a finite rating. Players that are not connected to player 0
    through matches get the error inf.
    """
    g = torch.tensor(goals, dtype=torch.float64)
    n = g.shape[0]
    played = (g + g.T) > 0
    g = g + 0.5 * played
    total = g + g.T
    linked = torch.zeros(n, dtype=torch.bool)
    linked[0] = True
    for _ in range(n):
        linked = linked | played[linked].any(0)
    free = [i for i in range(1, n) if linked[i]]
    r = torch.zeros(n, dtype=torch.float64)
    error = [0.0] + [math.inf] * (n - 1)
    if free:
        def information():
            p = torch.sigmoid(r[:, None] - r[None, :])
            w = total * p * (1 - p)
            return p, (torch.diag(w.sum(1)) - w)[free][:, free]

        for _ in range(200):                             # damped Newton steps on the log-likelihood
            p, info = information()
            step = torch.linalg.solve(info, (g - total * p).sum(1)[free])
            r[free] += step.clamp(-1.0, 1.0)
            if step.abs().max() < 1e-10:
                break
        var = torch.linalg.inv(information()[1]).diagonal()
        for k, i in enumerate(free):
            error[i] = float(var[k].sqrt()) * 400 / math.log(10)
    return (r * 400 / math.log(10)).tolist(), error
