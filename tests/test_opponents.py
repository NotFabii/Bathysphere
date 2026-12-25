import math

import pytest
import torch

from bathysphere import Env, OpponentPool, PPO, PPOConfig, Starts, elo, play
from bathysphere.opponents import goals_of_first, split_teams


def test_teams_and_goals():
    a, b = split_teams(3, 4, "cpu")
    assert a.tolist() == [0, 1, 4, 5, 10, 11] and b.tolist() == [2, 3, 6, 7, 8, 9]
    ga, gb = goals_of_first(torch.tensor([1, 2, 2]))      # blue: A, orange: B, orange in the swapped match: A
    assert (int(ga), int(gb)) == (2, 1)


def test_elo_recovers_ratings():
    true = [0.0, 150.0, 400.0]
    goals = [[0 if i == j else round(20_000 / (1 + 10 ** ((true[j] - true[i]) / 400))) for j in range(3)] for i in range(3)]
    ratings, errors = elo(goals)
    assert all(abs(r - t) < 1 for r, t in zip(ratings, true))
    assert errors[0] == 0 and all(0 < e < 5 for e in errors[1:])


def test_elo_shutout_and_unconnected():
    ratings, errors = elo([[0, 0, 0], [1000, 0, 0], [0, 0, 0]])
    assert 1000 < ratings[1] < 2000 and math.isfinite(errors[1])
    assert errors[2] == math.inf


def test_pool_covers_the_whole_training():
    net = torch.nn.Linear(1, 1)
    pool = OpponentPool(save_every=10, size=4)
    pool.start(net, 0)
    for it in range(1, 401):
        with torch.no_grad():
            net.weight.fill_(it)
        pool.update(net, it)
        assert len(pool.snapshots) <= 4
    its = [i for i, _ in pool.snapshots]
    assert its[0] == 0 and len(its) >= 2 and max(b - a for a, b in zip(its, its[1:])) <= 2 * pool.save_every
    assert all(w["weight"].item() == i for i, w in pool.snapshots[1:])
    assert pool.net.weight.item() == dict(pool.snapshots)[pool.current]["weight"].item()


def make(meshes, pool, seed=0):
    envs = [Env(meshes, 100, team_size=t, seed=seed + t, timeout_seconds=1.0) for t in (1, 2)]
    return PPO(envs, PPOConfig(batch_size=8 * 540, minibatch_size=2048, bootstrap_time_limit=True), opponents=pool)


def test_training_uses_only_own_samples(meshes, tmp_path):
    ppo = make(meshes, OpponentPool(fraction=0.2, save_every=2, swap_every=2, size=4))
    assert ppo.agent_steps == 8 * (180 + 360)             # 20 of 100 matches with half the cars played by an old version
    start = [p.clone() for p in ppo.opponents.net.parameters()]
    for _ in range(3):
        info = ppo.train_iteration()
        assert all(math.isfinite(v) for v in info.values())
    assert all(b["act"].shape[1] == n for b, n in zip(ppo._bufs, (180, 360)))
    assert info["steps"] == 3 * ppo.agent_steps and 0 <= info["old_goals_for"] and 0 <= info["old_goals_against"]
    assert [i for i, _ in ppo.opponents.snapshots] == [0, 2]
    assert not any(p.requires_grad for p in ppo.opponents.net.parameters())
    assert all(torch.equal(a, ppo.opponents.snapshots[0][1][k]) for a, k in zip(start, dict(ppo.net.named_parameters())))

    ppo.save(tmp_path / "with.pt")
    again = make(meshes, OpponentPool(size=4))
    again.load(tmp_path / "with.pt")
    assert [i for i, _ in again.opponents.snapshots] == [0, 2] and again.opponents.save_every == 2
    again.train_iteration()
    plain = make(meshes, None)
    plain.load(tmp_path / "with.pt")
    plain.save(tmp_path / "without.pt")
    again.load(tmp_path / "without.pt")                    # no history in the file: starts with the loaded network
    assert [i for i, _ in again.opponents.snapshots] == [3]


class Fixed:
    def __init__(self, action):
        self.action = action

    def act(self, obs):
        return torch.full((len(obs),), self.action, device=obs.device), None


def penalty(s):
    """Ball at rest in front of the orange goal, a blue car behind it: whoever drives straight on scores."""
    s.ball[:, 1] = 4000.0
    along = torch.arange(s.n_cars, device=s.device).repeat(s.n, 1) * 500.0
    s.place(slice(None), along, torch.where(along == 0, 3000.0, -4000.0))
    target = s.ball_target().clone()
    target[:, 1:, 1] = -9000.0                              # the others look at the far wall
    s.face(target)


@pytest.mark.parametrize("team", [1, 2])
def test_play_counts_for_the_right_player(meshes, team):
    env = Env(meshes, 512, team_size=team, seed=4, starts=Starts(penalty=(1.0, penalty)))
    table = env.actions.table
    go = int(((table[:, 0] == 1) & (table[:, 6] == 1) & (table[:, 1:6] == 0).all(1) & (table[:, 7] == 0)).nonzero()[0])
    idle = int((table == 0).all(1).nonzero()[0])
    a, b = play(env, Fixed(go), Fixed(idle), seconds=20)
    c, d = play(env, Fixed(idle), Fixed(go), seconds=20)
    assert a > 3 * b and d > 3 * c and a > 50
