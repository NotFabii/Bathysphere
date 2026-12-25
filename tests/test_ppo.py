"""Learner details that do not need a simulator."""
import pytest
import torch

from bathysphere import DefaultReward, Env, OpponentPool, PPO, PPOConfig
from bathysphere.ppo import RunningStd


def test_running_std_equals_all_samples_at_once():
    x = torch.randn(10_000, dtype=torch.float64) * 3 + 2
    r = RunningStd("cpu")
    for part in x.split([1000, 5000, 4000]):
        r.update(len(part), part.sum(), part.square().sum())
    assert abs(r.std.item() - x.std(unbiased=False).item()) < 1e-3
    assert abs(r.mean.item() - x.mean().item()) < 1e-3


class CutEnv:
    """All matches end at the same time limit. Observations are 0 while playing and 1 in final states."""
    obs_size, n_cars, n_sims, n_agents, can_truncate = 1, 2, 100, 200, True

    class actions:
        n = 3

    def reset(self):
        return torch.zeros(200, 1)

    def final_obs(self, sims):
        return torch.ones(len(sims) * 2, 1)


def test_time_limit_uses_value_of_final_state():
    env = CutEnv()
    ppo = PPO([env], PPOConfig(batch_size=200, hidden=()), device="cpu")
    with torch.no_grad():
        ppo.net.critic[0].weight.fill_(5.0)
        ppo.net.critic[0].bias.fill_(2.0)                 # V(final) = 7, V(playing) = 2
    val = ppo._values(torch.zeros(200, 1))
    few = torch.zeros(100, dtype=torch.bool)
    few[[3, 50, 99]] = True
    boot = ppo._final_values(env, val, few.repeat_interleave(2)).view(100, 2)
    assert (boot[few] == 7).all() and (boot[~few] == 0).all()
    boot = ppo._final_values(env, val, torch.ones(200, dtype=torch.bool)).view(100, 2)[:, 0]
    assert (boot == 7).sum() == PPO.TRUNCATION_SLOTS and (boot == 2).sum() == 100 - PPO.TRUNCATION_SLOTS


class PythonReward(DefaultReward):
    """Not marked as recordable, so step() runs as Python code."""


@pytest.mark.parametrize("own_code", [False, True])
def test_recorded_training_is_bit_identical(meshes, own_code):
    def train(graphs):
        torch.manual_seed(3)
        torch.cuda.manual_seed(3)
        envs = [Env(meshes, 256, team_size=t, seed=t, timeout_seconds=1.0, reward_fn=PythonReward() if own_code else None)
                for t in (1, 2)]
        cfg = PPOConfig(batch_size=9000, minibatch_size=4000, hidden=(64, 64), bootstrap_time_limit=True, cuda_graphs=graphs)
        ppo = PPO(envs, cfg, opponents=OpponentPool(0.2, save_every=2, swap_every=2))
        infos = []
        for i in range(8):
            if i == 5:                                    # all of this has to reach the recorded steps
                ppo.opt.param_groups[0]["lr"] = 1e-4
                cfg.ent_coef, cfg.clip = 0.05, 0.1
                envs[0].reward_fn.w_touch = 3.0
            infos.append({k: v for k, v in ppo.train_iteration().items() if k not in ("sps", "collect_s", "update_s")})
        assert (len(ppo._run_grad.graphs) > 0) == graphs and (len(ppo._run_step.graphs) > 0) == (graphs and not own_code)
        return infos, [p.detach().clone() for p in ppo.net.parameters()], [o.clone() for o in ppo.obs]

    (i0, w0, o0), (i1, w1, o1) = train(False), train(True)
    assert i0 == i1
    assert all(torch.equal(a, b) for a, b in zip(w0 + o0, w1 + o1))


def test_checkpoint_continues_exactly(meshes, tmp_path):
    def make():
        return PPO([Env(meshes, 128, seed=1)], PPOConfig(batch_size=2048, minibatch_size=1024, hidden=(32,)))

    a, b = make(), make()
    for _ in range(3):
        a.train_iteration()
        b.train_iteration()                               # b has recordings from before load()
    a.save(tmp_path / "c.pt")
    b.load(tmp_path / "c.pt")
    for src, dst in zip([a.obs[0], *a._all.values(), *a._bufs[0].values()], [b.obs[0], *b._all.values(), *b._bufs[0].values()]):
        dst.copy_(src)
    b._std.copy_(a._std)
    for p in (a, b):
        torch.cuda.manual_seed(0)
        p.update()
        p.update()
    assert all(torch.equal(x, y) for x, y in zip(a.net.parameters(), b.net.parameters()))
