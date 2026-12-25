"""Simulator and environment. Needs a GPU, the built library and BATHYSPHERE_MESHES."""
import pytest
import torch

from bathysphere import Env, LookupTableAction, Sim

N = 512


def random_controls(sim, table, gen):
    return table[torch.randint(0, len(table), (sim.n_sims, sim.n_cars), device="cuda", generator=gen)]


def shoot(sim, sims, side=1.0):
    """Ball flying into a goal in the given matches: side +1 = blue scores."""
    s = sim.state.clone()
    s[:, 0:9] = 0
    s[:, 1], s[:, 2], s[:, 4] = side * 4900.0, 300.0, side * 3000.0
    mask = torch.zeros(sim.n_sims, dtype=torch.bool, device="cuda")
    mask[sims] = True
    sim.set_state(s, mask)
    return mask


@pytest.mark.parametrize("n_cars", [2, 4, 6])
def test_transition_matches_step(meshes, n_cars):
    """Until a match scores, transition() and step() are the same physics, bit for bit."""
    a, b = (Sim(meshes, N, n_cars, 8, seed=3) for _ in range(2))
    table, gen = LookupTableAction().table, torch.Generator("cuda").manual_seed(0)
    same = torch.ones(N, dtype=torch.bool, device="cuda")
    for _ in range(300):
        ctl = random_controls(a, table, gen)
        goal_a = a.step(ctl)
        a.export()
        goal_b, done = b.transition(ctl)
        assert torch.equal(goal_a[same], goal_b[same])
        assert torch.equal(done, (goal_b > 0).to(torch.uint8))
        same &= goal_a == 0
        assert torch.equal(a.state[same], b.state[same])
    assert same.sum() > N // 2


def test_goal_keeps_final_state(meshes):
    sim = Sim(meshes, N, 2, 8)
    blue, orange = shoot(sim, slice(0, 100), 1.0), shoot(sim, slice(100, 200), -1.0)
    before = sim.state.clone()
    for _ in range(4):
        goal, done = sim.transition(torch.zeros_like(sim.controls))
        if goal.any():
            break
    assert torch.equal(goal == 1, blue) and torch.equal(goal == 2, orange)
    assert torch.equal(done == 1, blue | orange)
    assert (sim.final_view().ball_pos[blue, 1] > 5120).all() and (sim.final_view().ball_pos[orange, 1] < -5120).all()
    assert (sim.view().ball_pos[blue | orange, :2] == 0).all()              # new kickoff
    running = ~(blue | orange)
    assert torch.equal(sim.final_state[running], sim.state[running])
    assert before.shape == sim.state.shape


def test_time_limits(meshes):
    sim = Sim(meshes, N, 2, 8)
    zero = torch.zeros_like(sim.controls)
    for i in range(1, 11):
        _, done = sim.transition(zero, max_ticks=80)
        assert (done == (2 if i == 10 else 0)).all()
    for i in range(1, 6):                                                    # both counters started again
        _, done = sim.transition(zero, max_ticks=80, no_touch_ticks=40)
        assert (done == (2 if i == 5 else 0)).all()
    half = torch.arange(N, device="cuda") < N // 2
    sim.transition(zero, no_touch_ticks=16)
    sim.reset(half)
    _, done = sim.transition(zero, no_touch_ticks=16)
    assert torch.equal(done == 2, ~half)


def test_touch_restarts_no_touch_limit(meshes):
    sim = Sim(meshes, N, 2, 8)
    ctl = torch.zeros_like(sim.controls)
    ctl[..., 0] = ctl[..., 6] = 1.0                                          # kickoff: everybody drives at the ball
    since, touched_ever = torch.zeros(N, device="cuda"), torch.zeros(N, dtype=torch.bool, device="cuda")
    for _ in range(80):
        _, done = sim.transition(ctl, no_touch_ticks=400)
        touched = sim.final_view().touched.any(1)
        since = torch.where(touched, 0.0, since + 8)
        assert torch.equal(done == 2, (since >= 400) & (done != 1))
        since[done > 0] = 0
        touched_ever |= touched
    assert touched_ever.float().mean() > 0.2


def test_ball_prediction(meshes):
    """Prediction against the real simulation with the cars parked far away from the ball."""
    sim = Sim(meshes, N, 2, 8)
    gen = torch.Generator("cuda").manual_seed(1)
    s = sim.state.clone()
    u = torch.rand(N, 9, device="cuda", generator=gen) * 2 - 1
    s[:, 0:9] = u * torch.tensor([2500, 3500, 0, 1500, 1500, 800, 3, 3, 3], device="cuda")
    s[:, 2] = 900 + 600 * u[:, 2]
    sim.set_state(s)
    before = sim.state.clone()
    path = sim.predict_ball(60)
    sim.export()
    assert torch.equal(sim.state, before)
    assert torch.equal(path[:, 0], before[:, :9])
    clean = torch.ones(N, dtype=torch.bool, device="cuda")
    err = []
    for k in range(1, 61):
        goal, _ = sim.transition(torch.zeros_like(sim.controls))
        clean &= (sim.final_view().touched.sum(1) == 0) & (goal == 0)
        err.append((sim.final_state[:, :3] - path[:, k, :3]).norm(dim=1)[clean].max().item())
    assert clean.sum() > N // 2
    assert max(err) < 2.0, max(err)


def test_env_final_obs(meshes):
    env = Env(meshes, N, team_size=2, timeout_seconds=1.0)
    env.reset()
    for i in range(15):
        assert not env.can_truncate
        act = torch.randint(0, env.actions.n, (env.n_agents,), device="cuda")
        obs, r, term, trunc, goal = env.step(act)
    assert env.can_truncate and trunc.all() and not term.any()
    sims = torch.tensor([5, 0, 77], device="cuda")
    ref = env.obs_builder(env.sim.final_view(), env.sim.controls).view(N, 4, -1)[sims]
    assert torch.equal(env.final_obs(sims), ref.reshape(12, -1))
    assert not torch.equal(env.final_obs(sims), obs.view(N, 4, -1)[sims].reshape(12, -1))
    assert (env.prev_action == 0).all()


@pytest.mark.parametrize("team, n", [(1, 4096), (3, 2048)])
def test_equal_runs_are_bit_identical(meshes, team, n):
    table = LookupTableAction().table
    rng = torch.Generator("cuda").manual_seed(0)
    sims = [Sim(meshes, n, 2 * team, seed=1) for _ in range(3)]
    for _ in range(200):
        controls = table[torch.randint(len(table), (n, 2 * team), generator=rng, device="cuda")]
        for s in sims:
            s.transition(controls, max_ticks=3600)
        assert all(torch.equal(sims[0].final_state, s.final_state) and torch.equal(sims[0].state, s.state) for s in sims[1:])
