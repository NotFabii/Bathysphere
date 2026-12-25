"""High-throughput GPU-native PPO learner (sim -> obs -> policy -> sim, zero per-step CPU syncs).

Features:
- Pre-allocated GPU rollout buffers (zero per-iteration allocations)
- Zero GPU->CPU syncs during rollout collection and minibatch updates (single sync per iteration)
- Rollout steps and gradient steps are recorded once as CUDA graphs and replayed, so Python never holds up the GPU
- Fused CUDA Adam optimizer (fused=True) + optional BF16 mixed-precision Tensor Core acceleration
- Any number of GPUs: all gradients live in one flat tensor that is averaged in a single all-reduce per minibatch
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .distributed import Distributed
from .opponents import OpponentPool, goals_of_first, split_teams


@dataclass
class PPOConfig:
    batch_size: int = 100_000          # agent steps per iteration and GPU (over all envs)
    minibatch_size: int = 12_500       # per GPU: with N GPUs every gradient step uses N times as many samples
    epochs: int = 3
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    hidden: tuple = (256, 256, 256)
    bootstrap_time_limit: bool = False # count the value of the final state when a time limit ends an episode
    cuda_graphs: bool = True           # record the training steps as CUDA graphs: same results, much faster
    use_amp: bool = True               # BF16 autocast on Ampere/Ada/Blackwell Tensor Cores


def mlp(n_in: int, n_out: int, hidden: tuple) -> nn.Sequential:
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU(inplace=True)]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_size: int, n_actions: int, hidden: tuple):
        super().__init__()
        self.policy = mlp(obs_size, n_actions, hidden)
        self.critic = mlp(obs_size, 1, hidden)

    def act(self, obs: torch.Tensor, deterministic: bool = False):
        logits = self.policy(obs).float()
        if deterministic:
            a = logits.argmax(-1)
        else:
            a = torch.multinomial(F.softmax(logits, -1), 1).squeeze(-1)
        logp = F.log_softmax(logits, -1).gather(-1, a[:, None]).squeeze(-1)
        return a, logp

    def act_and_value(self, obs: torch.Tensor, deterministic: bool = False):
        logits = self.policy(obs).float()
        val = self.critic(obs).float().squeeze(-1)
        if deterministic:
            a = logits.argmax(-1)
        else:
            a = torch.multinomial(F.softmax(logits, -1), 1).squeeze(-1)
        logp = F.log_softmax(logits, -1).gather(-1, a[:, None]).squeeze(-1)
        return a, logp, val

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).float().squeeze(-1)


class RunningStd:
    """Running standard deviation of the discounted return, used to scale rewards."""

    def __init__(self, device):
        self.mean = torch.zeros((), device=device)
        self.var = torch.ones((), device=device)
        self.count = 1e-4

    def update(self, n: float, total: torch.Tensor, total_sq: torch.Tensor):
        """Adds n samples given by their sum and sum of squares (float64)."""
        b_mean = total / n
        b_var = (total_sq / n - b_mean * b_mean).clamp_min(0.0)
        tot = self.count + n
        delta = b_mean - self.mean
        self.mean = (self.mean + delta * (n / tot)).float()
        self.var = ((self.var * self.count + b_var * n + delta * delta * (self.count * n / tot)) / tot).float()
        self.count = tot

    @property
    def std(self):
        return self.var.sqrt().clamp_min(1e-4)


class Recorded:
    """Runs fn(*args), from the second call with the same args on as a recorded CUDA graph.

    A replay repeats exactly the GPU work of the recorded call on the same memory, without any Python in between. So fn
    may only read and write tensors that stay in place, and everything else it depends on has to be in args.
    """

    LIMIT = 16     # recordings kept; each one holds some GPU memory

    def __init__(self, fn, enabled: bool):
        self.fn, self.enabled = fn, enabled
        self.clear()

    def clear(self):
        """Needed when a tensor used by fn was replaced by another one."""
        self.graphs, self.seen = {}, set()

    def __call__(self, *args):
        if not self.enabled:
            return self.fn(*args)
        if args not in self.graphs:
            if args not in self.seen:               # the first call allocates and initialises things: not recordable
                self.seen.add(args)
                return self.fn(*args)
            if len(self.graphs) >= self.LIMIT:
                self.graphs.pop(next(iter(self.graphs)))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                self.fn(*args)                      # only recorded, nothing runs yet
            self.graphs[args] = graph
        self.graphs[args].replay()


class PPO:
    """envs: one or more Env, trained together. dist: result of init_distributed() to train on several GPUs; every
    process then has its own envs (with different seeds!) and the same configuration. opponents: plays part of the
    matches against older versions, see OpponentPool."""

    TRUNCATION_SLOTS = 64    # matches per step whose value at a time limit is computed exactly, see collect()

    def __init__(self, envs: list, cfg: PPOConfig | None = None, device="cuda", dist: Distributed | None = None,
                 opponents: OpponentPool | None = None):
        cfg = cfg or PPOConfig()
        self.envs, self.cfg, self.device = envs, cfg, torch.device(device)
        self.dist = dist or Distributed()
        obs_size, n_actions = envs[0].obs_size, envs[0].actions.n
        assert all(e.obs_size == obs_size and e.actions.n == n_actions for e in envs)
        self.net = ActorCritic(obs_size, n_actions, cfg.hidden).to(self.device)
        self.dist.broadcast_model(self.net)
        if self.dist.enabled:                       # same network, but different actions in every process
            torch.manual_seed((torch.initial_seed() + 7919 * self.dist.rank) % 2**63)
        # Every .grad is a view into one flat tensor: one all-reduce, one norm and one zero_() for the whole network.
        params = list(self.net.parameters())
        self.flat_grad = torch.zeros(sum(p.numel() for p in params), device=self.device)
        for p, g in zip(params, self.flat_grad.split([p.numel() for p in params])):
            p.grad = g.view_as(p)
        cuda = self.device.type == "cuda"
        # lr and the loss settings are tensors, so that changing them also works with recorded steps.
        self._lr = torch.tensor(cfg.lr, device=self.device)
        self._hyper = torch.zeros(4, device=self.device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self._lr if cuda else cfg.lr, eps=1e-5, fused=cuda,
                                    capturable=cuda)
        self.amp_enabled = bool(cfg.use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.ret_std = RunningStd(self.device)
        self.obs = [e.reset().clone() for e in envs]    # all agents, overwritten in every step
        # With opponents: per env the agents that learn, the agents played by the old version, and how many matches those
        # are in (always the first ones). Without: None.
        self.opponents = opponents
        self._split = [self._split_env(e) if opponents else None for e in envs]
        self.n_learning = [len(s[0]) if s else e.n_agents for s, e in zip(self._split, envs)]
        if opponents:
            opponents.start(self.net, 0, self.dist.rank)
        self.ret_acc = [torch.zeros(n, device=self.device) for n in self.n_learning]
        n_agents = sum(self.n_learning)
        self.horizon = max(1, -(-cfg.batch_size // n_agents))
        self.dist.check_equal("(horizon, agents, PPOConfig)", (self.horizon, self.n_learning, cfg))
        # Rollout buffers, allocated once. The samples of all envs lie one after the other in the same tensors, so the
        # update can use them without copying.
        T, dev = self.horizon, self.device
        n = self.agent_steps
        self._all = {"obs": torch.empty(n, obs_size, device=dev), "act": torch.empty(n, dtype=torch.long, device=dev),
                     **{k: torch.empty(n, device=dev) for k in ("logp", "rew", "done", "boot", "adv", "ret")}}
        self._bufs, first = [], 0
        for A in self.n_learning:
            b = {k: v[first:first + T * A].view(T, A, *v.shape[1:]) for k, v in self._all.items()}
            b["val"] = torch.empty(T + 1, A, device=dev)
            self._bufs.append(b)
            first += T * A
        self._now = [(torch.zeros(A, dtype=torch.long, device=dev), torch.zeros(A, device=dev), torch.zeros(A, device=dev))
                     for A in self.n_learning]                      # action, logp, value of the current step
        self._t = torch.zeros(1, dtype=torch.long, device=dev)      # current step of the rollout
        self._sums = torch.zeros(7, dtype=torch.float64, device=dev)
        self._std = torch.ones((), device=dev)
        self._idx = torch.zeros(min(n, cfg.minibatch_size), dtype=torch.long, device=dev)
        self._losses = torch.zeros(4, device=dev)
        rec = bool(cfg.cuda_graphs and cuda)
        self._run_act, self._run_step, self._run_gae = (Recorded(f, rec) for f in (self._act, self._act_and_step, self._gae))
        self._run_grad, self._run_opt = Recorded(self._gradient, rec), Recorded(self._optimize, rec)
        self._names = {}        # parts of the reward per (env, recording), see Env.term_names
        self.total_steps = 0
        self.iteration = 0

    def _split_env(self, env):
        matches = self.opponents.n_matches(env.n_sims)
        own, old = split_teams(matches, env.n_cars, self.device)
        return torch.cat((own, torch.arange(matches * env.n_cars, env.n_agents, device=self.device))), old, matches

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def _values(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
            return self.net.value(obs)

    def _final_values(self, env, val: torch.Tensor, trunc: torch.Tensor) -> torch.Tensor:
        """[A]: value of the state in which an agent's episode was cut off by a time limit, 0 for all others.

        A time limit is not the end of the game, so the future after it still counts (bootstrap_time_limit). Fixed number
        of slots, because asking the GPU how many there are would stall it. If more matches are cut off in one step (e.g.
        all of them, when nobody scores after a common start), the rest uses the value one step earlier, a close
        approximation.
        """
        boot = torch.where(trunc, val, 0.0)
        cut = trunc.view(env.n_sims, env.n_cars)[:, 0].to(torch.int32)
        hit, sims = cut.topk(min(self.TRUNCATION_SLOTS, env.n_sims))
        exact = self._values(env.final_obs(sims)).view(-1, env.n_cars)
        boot.view(env.n_sims, env.n_cars)[sims] = exact * hit[:, None]
        return boot

    @torch.no_grad()
    def _act(self, k: int):
        """Actions of the learning agents of env k, and the inputs of the later update."""
        b, split = self._bufs[k], self._split[k]
        obs = self.obs[k][split[0]] if split else self.obs[k]
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
            out = self.net.act_and_value(obs)
        for now, x in zip(self._now[k], out):
            now.copy_(x)
        b["obs"].index_copy_(0, self._t, obs[None])
        for name, x in zip(("act", "logp", "val"), self._now[k]):
            b[name].index_copy_(0, self._t, x[None])

    @torch.no_grad()
    def _step(self, k: int, gamma: float):
        """Plays one step of env k and stores the outcome."""
        env, b, split = self.envs[k], self._bufs[k], self._split[k]
        a, _, val = self._now[k]
        if split:
            own, old, matches = split
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
                a_old, _ = self.opponents.net.act(self.obs[k][old])
            a = torch.empty(env.n_agents, dtype=a.dtype, device=self.device).index_copy_(0, own, a)
            a.index_copy_(0, old, a_old)
        obs, r, term, trunc, goal = env.step(a)
        done = term | trunc
        episodes = done.sum() // env.n_cars
        if self.cfg.bootstrap_time_limit and env.can_truncate:
            if split:
                val = torch.zeros(env.n_agents, device=self.device).index_copy_(0, own, val)
            boot = self._final_values(env, val, trunc)
            b["boot"].index_copy_(0, self._t, (boot[own] if split else boot)[None])
        old_for = old_against = torch.zeros((), device=self.device)
        if split:
            r, done = r[own], done[own]
            old_for, old_against = goals_of_first(goal[:matches])
        self.obs[k].copy_(obs)
        done = done.to(torch.float32)
        b["rew"].index_copy_(0, self._t, r[None])
        b["done"].index_copy_(0, self._t, done[None])
        acc = self.ret_acc[k]
        acc.mul_(gamma).add_(r)
        self._sums += torch.stack([x.double() for x in (
            acc.sum(dtype=torch.float64), acc.double().square().sum(), (goal > 0).sum(),
            env.sim.final_view().touched.sum(), episodes, old_for, old_against)])
        acc.mul_(1.0 - done)
        self._t += 1

    def _act_and_step(self, k: int, gamma: float, _key):
        self._act(k)
        self._step(k, gamma)

    @torch.no_grad()
    def collect(self) -> dict:
        """Plays `horizon` steps in every env into the rollout buffers."""
        T, gamma = self.horizon, self.cfg.gamma
        self._sums.zero_()
        self._all["boot"].zero_()
        names = [()] * len(self.envs)
        for k, env in enumerate(self.envs):
            self._t.zero_()
            if hasattr(env, "term_sums"):
                env.term_sums.zero_()
            for _ in range(T):
                key = env.record_key() if self._run_step.enabled and hasattr(env, "record_key") else None
                if key is None:                                     # own Python code in the env: record only the network
                    self._run_act(k)
                    self._step(k, gamma)
                else:
                    ticks = env.elapsed
                    self._run_step(k, gamma, key)
                    env.elapsed = ticks + env.sim.tick_skip         # a replay does not run the Python code of step()
                    env.term_names = self._names.setdefault((k, key), getattr(env, "term_names", ()))
            names[k] = getattr(env, "term_names", ())
            self._bufs[k]["val"][T].copy_(self._values(self.obs[k][self._split[k][0]] if self._split[k] else self.obs[k]))
        rew_mean = torch.stack([b["rew"].mean() for b in self._bufs]).mean()

        # One exchange between the GPUs and one GPU->CPU sync per rollout.
        sums = self.dist.sum_(torch.cat((self._sums, rew_mean.double()[None])))
        self.ret_std.update(float(self.agent_steps * self.dist.world_size), sums[0], sums[1])
        self._std.copy_(self.ret_std.std)
        _, _, goals, touches, episodes, n_for, n_against, rew = sums.tolist()
        stats = {"reward": rew / self.dist.world_size, "goals": int(goals), "touches": touches, "episodes": int(episodes)}
        if self.opponents:
            stats.update(old_goals_for=int(n_for), old_goals_against=int(n_against))
        if any(names):
            stats.update(self._reward_parts(names))
        return stats

    def _reward_parts(self, names: list) -> dict:
        """For every part of the reward: mean per agent step (reward/name) and share of the total size
        (reward_share/name), over all envs and GPUs.

        Parts such as goals add up to zero in self-play because one side gains what the other loses. The share uses
        absolute values and shows how much a part really weighs.
        """
        sums = self.dist.sum_(torch.stack([e.term_sums for e in self.envs])).tolist()
        steps = self.horizon * sum(e.n_agents for e in self.envs) * self.dist.world_size
        mean, size = {}, {}
        for terms, (total, absolute) in zip(names, sums):
            for i, name in enumerate(terms):
                mean[name] = mean.get(name, 0.0) + total[i] / steps
                size[name] = size.get(name, 0.0) + absolute[i] / steps
        whole = sum(size.values()) or 1.0
        return {**{f"reward/{k}": v for k, v in mean.items()}, **{f"reward_share/{k}": v / whole for k, v in size.items()}}

    # ------------------------------------------------------------------ update
    @torch.no_grad()
    def _gae(self, k: int, gamma: float, lam: float):
        """Advantages and value targets of env k, from rewards in units of the running return spread."""
        b = self._bufs[k]
        val, going = b["val"], 1.0 - b["done"]
        delta = b["rew"] / self._std + gamma * b["boot"] + gamma * val[1:] * going - val[:-1]
        going = going * (gamma * lam)
        last = torch.zeros_like(delta[0])
        for t in reversed(range(self.horizon)):
            last = delta[t] + going[t] * last
            b["adv"][t].copy_(last)
        torch.add(b["adv"], val[:-1], out=b["ret"])

    def _gradient(self, m: int):
        """Gradient of the loss over the samples _idx[:m]."""
        idx, d = self._idx[:m], self._all
        clip, vf_coef, ent_coef, _ = self._hyper.unbind()
        obs, act, logp_old, adv, ret = (d[k].index_select(0, idx) for k in ("obs", "act", "logp", "adv", "ret"))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled, cache_enabled=False):
            logits = self.net.policy(obs).float()
            val = self.net.critic(obs).float().squeeze(-1)
        logp_all = F.log_softmax(logits, -1)
        logp = logp_all.gather(-1, act[:, None]).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
        ratio = (logp - logp_old).exp()
        pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
        vloss = F.mse_loss(val, ret)
        self.flat_grad.zero_()
        (pg + vf_coef * vloss - ent_coef * entropy).backward()
        with torch.no_grad():
            clipped = ((ratio - 1.0).abs() > clip).to(torch.float32).mean()
            self._losses += torch.stack((pg, vloss, entropy, clipped))

    @torch.no_grad()
    def _optimize(self):
        self.flat_grad.mul_((self._hyper[3] / (self.flat_grad.norm() + 1e-6)).clamp_max(1.0))
        self.opt.step()

    def update(self) -> dict:
        """Improves the network with the samples of the last collect()."""
        cfg, n = self.cfg, self.agent_steps
        self._hyper.copy_(torch.tensor((cfg.clip, cfg.vf_coef, cfg.ent_coef, cfg.max_grad_norm)))
        self._keep_lr_in_place()
        for k in range(len(self.envs)):
            self._run_gae(k, cfg.gamma, cfg.gae_lambda)
        # Mean and standard deviation over the samples of all GPUs
        adv = self._all["adv"]
        adv64 = adv.double()
        s1, s2 = self.dist.sum_(torch.stack((adv64.sum(), adv64.square().sum())))
        n_all = n * self.dist.world_size
        adv_std = ((s2 - s1 * s1 / n_all).clamp_min(0.0) / (n_all - 1)).sqrt()
        adv.copy_((adv64 - s1 / n_all) / (adv_std + 1e-8))
        self._losses.zero_()
        n_mb = 0
        for _ in range(cfg.epochs):
            for idx in torch.randperm(n, device=self.device).split(cfg.minibatch_size):
                self._idx[:len(idx)].copy_(idx)
                self._run_grad(len(idx))
                self.dist.mean_(self.flat_grad)
                self._run_opt()
                n_mb += 1
        # Single GPU->CPU sync after all epochs!
        vals = self.dist.mean_(self._losses / max(n_mb, 1)).tolist()
        return {"policy_loss": vals[0], "value_loss": vals[1], "entropy": vals[2], "clip_frac": vals[3]}

    def _keep_lr_in_place(self):
        """Takes over a learning rate that was set in opt.param_groups (schedulers, checkpoints) into the fixed tensor."""
        for g in self.opt.param_groups:
            if g["capturable"] and g["lr"] is not self._lr:
                self._lr.fill_(float(g["lr"]))
                g["lr"] = self._lr

    # ------------------------------------------------------------------ loop
    @property
    def agent_steps(self) -> int:
        """Agent steps per iteration on this GPU, without those of old versions."""
        return self.horizon * sum(self.n_learning)

    def train_iteration(self):
        t0 = time.perf_counter()
        stats = self.collect()
        t1 = time.perf_counter()
        info = self.update()
        t2 = time.perf_counter()
        steps = self.agent_steps * self.dist.world_size
        self.total_steps += steps
        self.iteration += 1
        if self.iteration % 100 == 0:
            self.dist.broadcast_model(self.net)     # different GPU models round differently; stop that from adding up
        if self.opponents:
            self.opponents.update(self.net, self.iteration)
        info.update(stats)
        info.update({"steps": self.total_steps, "sps": steps / (t2 - t0), "collect_s": t1 - t0, "update_s": t2 - t1})
        return info

    def save(self, path: str):
        """Writes a checkpoint. With several GPUs only process 0 writes; calling it everywhere is fine."""
        if not self.dist.is_main:
            return
        tmp = f"{path}.tmp"
        opt = self.opt.state_dict()
        opt["param_groups"] = [{**g, "lr": float(g["lr"])} for g in opt["param_groups"]]
        torch.save({"net": self.net.state_dict(), "opt": opt, "cfg": self.cfg.__dict__,
                    "steps": self.total_steps, "iteration": self.iteration,
                    "ret_std": (self.ret_std.mean, self.ret_std.var, self.ret_std.count),
                    "opponents": self.opponents.state_dict() if self.opponents else None}, tmp)
        os.replace(tmp, path)      # never leaves a half-written checkpoint behind

    def load(self, path: str):
        """Loads a checkpoint, no matter on how many GPUs it was written. Only process 0 needs the file."""
        ck = self.dist.broadcast_object(torch.load(path, map_location="cpu") if self.dist.is_main else None)
        self.net.load_state_dict(ck["net"])
        for g in ck["opt"]["param_groups"]:         # also reads checkpoints of version 1
            g["capturable"] = self.device.type == "cuda"
        self.opt.load_state_dict(ck["opt"])
        self._keep_lr_in_place()
        self._run_opt.clear()                       # the optimizer has new tensors now
        self.total_steps, self.iteration = ck["steps"], ck["iteration"]
        mean, var, count = ck["ret_std"]
        self.ret_std.mean, self.ret_std.var, self.ret_std.count = mean.to(self.device), var.to(self.device), count
        if self.opponents:
            if ck.get("opponents"):
                self.opponents.load_state_dict(ck["opponents"])
            else:
                self.opponents.start(self.net, self.iteration, self.dist.rank)
