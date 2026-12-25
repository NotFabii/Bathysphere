"""Several processes must learn exactly like one. Uses gloo, so one GPU (or none for the first test) is enough."""
import math
import os
import socket

import pytest
import torch
import torch.multiprocessing as mp

from bathysphere import Env, PPO, PPOConfig, init_distributed

T, AGENTS, OBS, ACTIONS = 8, 32, 12, 5


class FakeEnv:
    """Only the sizes; the tests fill the rollout buffers with their own data."""
    obs_size, n_cars = OBS, 2

    class actions:
        n = ACTIONS

    def __init__(self, n_agents):
        self.n_agents, self.n_sims = n_agents, n_agents // 2

    def reset(self):
        return torch.zeros(self.n_agents, OBS)


def start(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), LOCAL_RANK=str(rank),
                      WORLD_SIZE=str(world))
    return init_distributed("gloo")


def spawn(fn, world, *args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(fn, args=(world, port, *args), nprocs=world)


def fake_batch(it):
    g = torch.Generator().manual_seed(it)
    return (torch.randn(T, AGENTS, OBS, generator=g), torch.randint(0, ACTIONS, (T, AGENTS), generator=g),
            torch.full((T, AGENTS), -math.log(ACTIONS)), torch.randn(T + 1, AGENTS, generator=g),
            torch.randn(T, AGENTS, generator=g), (torch.rand(T, AGENTS, generator=g) < 0.1).float())


def learn(dist, seed):
    torch.manual_seed(seed)
    world, rank = (dist.world_size, dist.rank) if dist else (1, 0)
    n = AGENTS // world
    ppo = PPO([FakeEnv(n)], PPOConfig(batch_size=T * n, minibatch_size=T * n, hidden=(32, 32)), device="cpu", dist=dist)
    infos = []
    for it in range(5):
        for name, x in zip(("obs", "act", "logp", "val", "rew", "done"), fake_batch(it)):
            ppo._bufs[0][name].copy_(x[:, rank * n:(rank + 1) * n])
        ppo._all["boot"].zero_()
        infos.append(ppo.update())
    return torch.cat([p.detach().flatten() for p in ppo.net.parameters()]), infos


def _equivalence(rank, world, port, out):
    dist = start(rank, world, port)
    weights, infos = learn(dist, seed=rank)            # different start weights: process 0 must win
    torch.save((weights, infos), f"{out}/{rank}.pt")
    dist.close()


@pytest.mark.parametrize("world", [2, 4])
def test_same_result_as_one_process(tmp_path, world):
    spawn(_equivalence, world, str(tmp_path))
    ref, ref_infos = learn(None, seed=0)
    res = [torch.load(tmp_path / f"{r}.pt") for r in range(world)]
    for weights, infos in res:
        assert torch.equal(weights, res[0][0])
        assert infos == res[0][1]
    assert (res[0][0] - ref).abs().max() < 1e-5
    for a, b in zip(res[0][1], ref_infos):
        assert all(abs(a[k] - b[k]) < 1e-4 for k in b)


def _mismatch(rank, world, port):
    dist = start(rank, world, port)
    with pytest.raises(ValueError, match="same in all processes"):
        PPO([FakeEnv(8)], PPOConfig(minibatch_size=16 + rank, hidden=(8,)), device="cpu", dist=dist)
    dist.close()


def test_different_settings_are_refused():
    spawn(_mismatch, 2)


def _train(rank, world, port, meshes, out):
    dist = start(rank, world, port)
    env = Env(meshes, 256, team_size=1, seed=rank, timeout_seconds=1.0)
    cfg = PPOConfig(batch_size=8 * env.n_agents, minibatch_size=2 * env.n_agents, bootstrap_time_limit=True)
    ppo = PPO([env], cfg, dist=dist)
    for _ in range(4):
        info = ppo.train_iteration()
    assert info["steps"] == 4 * 8 * 512 * world and info["episodes"] >= 0
    assert all(math.isfinite(v) for v in info.values())
    ppo.save(f"{out}/ck.pt")
    if dist.enabled:
        torch.distributed.barrier()
    path = f"{out}/ck.pt" if rank == 0 else "only process 0 needs the file"
    again = PPO([Env(meshes, 256, team_size=1, seed=50 + rank)], cfg, dist=dist)
    again.load(path)
    again.train_iteration()
    torch.save([[p.detach().cpu() for p in x.net.parameters()] for x in (ppo, again)]
               + [[ppo.ret_std.std.cpu()], [ppo._bufs[0]["obs"].cpu()]], f"{out}/{rank}.pt")
    dist.close()


def test_training_with_simulator(meshes, tmp_path):
    """Two processes on one GPU: different matches, identical networks, also after loading a checkpoint."""
    spawn(_train, 2, meshes, str(tmp_path))
    a, b = (torch.load(tmp_path / f"{r}.pt") for r in range(2))
    for x, y in zip(a[0] + a[1] + a[2], b[0] + b[1] + b[2]):
        assert torch.equal(x, y)
    assert not torch.equal(a[3][0], b[3][0])
