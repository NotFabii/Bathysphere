import csv

import pytest
import torch

from bathysphere import DefaultReward, Env, PPO, PPOConfig, SITUATIONS, Sim, Starts, State, TrainLog, find_sims
from bathysphere.starts import swap_sides


@pytest.mark.parametrize("n_cars", [2, 4, 6])
@pytest.mark.parametrize("name", list(SITUATIONS))
def test_situations_are_playable(meshes, name, n_cars):
    torch.manual_seed(0)
    states = Starts(pool=2048, **{name: 1.0}).build(n_cars, "cuda")
    sim = Sim(meshes, len(states), n_cars, tick_skip=1)
    s = sim.set_state(states)
    begin = State.from_tensor(states, n_cars)
    assert torch.allclose(s.car_pos, begin.car_pos, atol=0.01) and torch.allclose(s.car_forward, begin.car_forward, atol=1e-4)
    assert torch.equal(s.team, begin.team) and torch.equal(s.on_ground, begin.on_ground)
    before = s.ball_vel.clone()
    sim.step(torch.zeros(len(states), n_cars, 8, device="cuda"))
    s = sim.export()
    # Nothing starts inside something else: no jump of the ball speed, no car thrown away in the first tick
    assert ((s.ball_vel - before).norm(dim=-1) < 60).float().mean() > 0.99
    assert (s.car_vel - begin.car_vel).norm(dim=-1).max() < 400
    blue = (begin.ball_vel[:, 1] > 0).float().mean()
    assert 0.4 < blue < 0.6                                        # both sides get the same roles


def test_shot_goes_in_if_nobody_saves(meshes):
    torch.manual_seed(1)
    states = Starts(pool=1024, shot=1.0).build(2, "cuda")
    sim = Sim(meshes, 1024, 2)
    path = sim.predict_ball(60, state=states)
    assert (path[:, -1, 1].abs() > 5120).float().mean() > 0.6


def test_swap_sides_twice_is_identity():
    states = Starts(pool=100, random=1.0).build(4, "cpu")
    assert torch.allclose(swap_sides(swap_sides(states, 4), 4), states)


def test_share_of_starts(meshes):
    torch.manual_seed(2)
    env = Env(meshes, 4096, starts=Starts(air=0.25), timeout_seconds=1.0)
    env.reset()
    ball = lambda: env.sim.view().ball_pos[:, 2] > 500                 # noqa: E731
    assert abs(ball().float().mean() - 0.25) < 0.03
    idx = torch.zeros(env.n_agents, dtype=torch.long, device="cuda")
    for _ in range(15):
        _, _, _, trunc, _ = env.step(idx)
    assert trunc.float().mean() > 0.99 and abs(ball().float().mean() - 0.25) < 0.03


def test_own_situations(meshes):
    def mine(s):
        s.ball[:, 2] = 1000.0

    env = Env(meshes, 64, starts=Starts(mine=(1.0, mine)))
    env.reset()
    assert (env.sim.view().ball_pos[:, 2] - 1000).abs().max() < 0.01
    saved = env.sim.export() and env.sim.state.clone()
    env = Env(meshes, 64, starts=Starts(saved=(1.0, saved)))
    env.reset()
    assert (env.sim.view().ball_pos[:, 2] - 1000).abs().max() < 0.01


@pytest.mark.parametrize("bad", ["foo=0.1", "air=2", "air=0.6,wall=0.6", "air", "air=x"])
def test_wrong_shares(bad):
    with pytest.raises(ValueError):
        Starts.parse(bad)


class OwnParts:
    recordable = True

    def __call__(self, s, goal):
        return {"boost": 0.01 * s.boost, "minus": -0.02 * s.boost}


def test_recorded_starts_and_parts_are_bit_identical(meshes):
    def train(graphs):
        torch.manual_seed(3)
        torch.cuda.manual_seed(3)
        envs = [Env(meshes, 256, seed=1, timeout_seconds=1.0, starts=Starts(pool=512, air=0.3, random=0.3)),
                Env(meshes, 256, seed=2, reward_fn=OwnParts())]
        ppo = PPO(envs, PPOConfig(batch_size=8192, minibatch_size=4096, hidden=(32,), cuda_graphs=graphs))
        out = []
        for i in range(8):
            envs[0].reward_fn.w_touch = 0.0 if i in (3, 6) else 1.0       # the parts change, old recordings come back
            out.append({k: v for k, v in ppo.train_iteration().items() if k not in ("sps", "collect_s", "update_s")})
        return out, [p.detach().clone() for p in ppo.net.parameters()]

    (a, wa), (b, wb) = train(False), train(True)
    assert a == b and all(torch.equal(x, y) for x, y in zip(wa, wb))
    assert "reward/touch" in a[5] and "reward/touch" not in a[6]
    part = {k[7:]: v for k, v in a[7].items() if k.startswith("reward/")}
    assert part["minus"] == pytest.approx(-2 * part["boost"], rel=1e-5)
    assert sum(part.values()) == pytest.approx(a[7]["reward"], rel=1e-3)      # equally many agents in both envs
    assert sum(v for k, v in a[7].items() if k.startswith("reward_share/")) == pytest.approx(1.0)


def test_default_reward_is_sum_of_terms(meshes):
    env = Env(meshes, 128, team_size=2, reward_fn=DefaultReward(w_face_ball=0.1))
    s, goal = env.sim.view(), torch.randint(0, 3, (128,), device="cuda")
    terms = env.reward_fn.terms(s, goal)
    assert set(terms) == {"goal", "touch", "vel_to_ball", "face_ball", "ball_to_goal"}
    assert torch.allclose(env.reward_fn(s, goal), sum(terms.values()))


def test_log_resume_and_new_columns(tmp_path):
    def rows():
        with open(tmp_path / "log.csv", newline="") as f:
            return list(csv.DictReader(f))

    log = TrainLog(str(tmp_path))
    for i in range(1, 6):
        log.write(i, {"reward": i / 3, "reward/goal": 0.5})
    log.close()
    log = TrainLog(str(tmp_path), resume_at=3)
    log.write(4, {"reward": 9.0, "reward/touch": 0.25})
    log.write(5, {"reward": 9.5, "reward/goal": 1.0, "goals": 7})
    log.close()
    r = rows()
    assert [x["iteration"] for x in r] == ["1", "2", "3", "4", "5"]
    assert r[2]["reward"] == "1.0" and r[3]["reward/goal"] == "" and r[3]["reward/touch"] == "0.25"
    assert r[4]["goals"] == "7" and r[4]["reward/goal"] == "1.0"
    TrainLog(str(tmp_path)).write(1, {"reward": 0.0})                  # a new run keeps the old file
    assert len(rows()) == 1 and (tmp_path / "log_old1.csv").exists()


def test_find_sims(meshes):
    seen = []
    n = find_sims(lambda k: [Env(meshes, k)], PPOConfig(batch_size=8192, minibatch_size=4096, hidden=(32,)),
                  min_horizon=8, seconds=0.1, report=lambda k, s: seen.append((k, s)))
    assert n in [k for k, _ in seen] and n * 2 * 8 <= 8192 and all(s > 0 for _, s in seen)
