"""High-throughput GPU-native PPO learner (sim -> obs -> policy -> sim, zero per-step CPU syncs).

Features:
- Pre-allocated GPU rollout buffers (zero per-iteration allocations)
- Zero GPU->CPU syncs during rollout collection and minibatch updates (single sync per iteration)
- Fused CUDA Adam optimizer (fused=True) + optional BF16 mixed-precision Tensor Core acceleration
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PPOConfig:
    batch_size: int = 100_000          # agent steps per iteration (over all envs)
    minibatch_size: int = 12_500
    epochs: int = 3
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    max_grad_norm: float = 0.5
    hidden: tuple = (256, 256, 256)
    use_amp: bool = True               # BF16 autocast on Ampere/Ada/Blackwell Tensor Cores


def mlp(n_in: int, n_out: int, hidden: tuple) -> nn.Sequential:
    layers, d = [], n_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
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

    def update(self, x: torch.Tensor):
        b_mean, b_var, b_n = x.mean(), x.var(unbiased=False), x.numel()
        tot = self.count + b_n
        delta = b_mean - self.mean
        self.mean = self.mean + delta * (b_n / tot)
        self.var = (self.var * self.count + b_var * b_n + delta * delta * (self.count * b_n / tot)) / tot
        self.count = tot

    @property
    def std(self):
        return self.var.sqrt().clamp_min(1e-4)


class PPO:
    def __init__(self, envs: list, cfg: PPOConfig = PPOConfig(), device="cuda"):
        self.envs, self.cfg, self.device = envs, cfg, torch.device(device)
        obs_size, n_actions = envs[0].obs_size, envs[0].actions.n
        assert all(e.obs_size == obs_size and e.actions.n == n_actions for e in envs)
        self.net = ActorCritic(obs_size, n_actions, cfg.hidden).to(self.device)
        fused_ok = self.device.type == "cuda"
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5, fused=fused_ok)
        self.amp_enabled = bool(cfg.use_amp and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.ret_std = RunningStd(self.device)
        self.obs = [e.reset() for e in envs]
        self.ret_acc = [torch.zeros(e.n_agents, device=self.device) for e in envs]
        n_agents = sum(e.n_agents for e in envs)
        self.horizon = max(1, -(-cfg.batch_size // n_agents))
        # Pre-allocate persistent GPU rollout buffers (zero malloc overhead per iteration)
        T = self.horizon
        self._bufs = []
        for e in envs:
            A = e.n_agents
            self._bufs.append((
                torch.empty(T, A, e.obs_size, device=self.device),
                torch.empty(T, A, dtype=torch.long, device=self.device),
                torch.empty(T, A, device=self.device),
                torch.empty(T + 1, A, device=self.device),
                torch.empty(T, A, device=self.device),
                torch.empty(T, A, device=self.device),
            ))
        self.total_steps = 0
        self.iteration = 0

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self):
        T = self.horizon
        batches = []
        goals_t = torch.zeros((), dtype=torch.int64, device=self.device)
        touches_t = torch.zeros((), dtype=torch.float32, device=self.device)
        episodes_t = torch.zeros((), dtype=torch.int64, device=self.device)
        rew_mean_t = torch.zeros((), dtype=torch.float32, device=self.device)
        for k, env in enumerate(self.envs):
            obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = self._bufs[k]
            obs = self.obs[k]
            for t in range(T):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                    a, logp, val = self.net.act_and_value(obs)
                obs_buf[t].copy_(obs)
                act_buf[t].copy_(a)
                logp_buf[t].copy_(logp)
                val_buf[t].copy_(val)
                obs, r, term, trunc, goal = env.step(a)
                done_b = term | trunc
                done = done_b.to(torch.float32)
                rew_buf[t].copy_(r)
                done_buf[t].copy_(done)
                self.ret_acc[k] = self.ret_acc[k] * (self.cfg.gamma * (1.0 - done)) + r
                self.ret_std.update(self.ret_acc[k])
                goals_t += (goal > 0).sum()
                touches_t += env.sim.view().touched.sum()
                episodes_t += done_b.sum() // env.n_cars
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                val_buf[T].copy_(self.net.value(obs))
            self.obs[k] = obs
            rew_mean_t += rew_buf.mean() / len(self.envs)
            batches.append((obs_buf, act_buf, logp_buf, val_buf, rew_buf / self.ret_std.std, done_buf))
        # Single GPU->CPU sync for rollout stats (instead of 3*T syncs!)
        stats = {
            "reward": rew_mean_t.item(),
            "goals": int(goals_t.item()),
            "touches": touches_t.item(),
            "episodes": int(episodes_t.item()),
        }
        return batches, stats

    def gae(self, val, rew, done):
        T = rew.shape[0]
        adv = torch.empty_like(rew)
        last = torch.zeros_like(rew[0])
        gamma, gl = self.cfg.gamma, self.cfg.gamma * self.cfg.gae_lambda
        for t in reversed(range(T)):
            nonterm = 1.0 - done[t]
            delta = rew[t] + gamma * val[t + 1] * nonterm - val[t]
            last = delta + gl * nonterm * last
            adv[t] = last
        return adv, adv + val[:-1]

    # ------------------------------------------------------------------ update
    def update(self, batches):
        cfg = self.cfg
        if len(batches) == 1:
            o, a, lp, v, r, d = batches[0]
            ad, rt = self.gae(v, r, d)
            obs = o.flatten(0, 1)
            act = a.flatten()
            logp_old = lp.flatten()
            adv = ad.flatten()
            ret = rt.flatten()
        else:
            obs_l, act_l, logp_l, adv_l, ret_l = [], [], [], [], []
            for o, a, lp, v, r, d in batches:
                ad, rt = self.gae(v, r, d)
                obs_l.append(o.flatten(0, 1)); act_l.append(a.flatten()); logp_l.append(lp.flatten())
                adv_l.append(ad.flatten()); ret_l.append(rt.flatten())
            obs, act, logp_old = torch.cat(obs_l), torch.cat(act_l), torch.cat(logp_l)
            adv, ret = torch.cat(adv_l), torch.cat(ret_l)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        pg_acc = torch.zeros((), device=self.device)
        vf_acc = torch.zeros((), device=self.device)
        ent_acc = torch.zeros((), device=self.device)
        cf_acc = torch.zeros((), device=self.device)
        n_mb = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, cfg.minibatch_size):
                idx = perm[i:i + cfg.minibatch_size]
                ob = obs[idx]
                ac = act[idx]
                lp_old = logp_old[idx]
                av = adv[idx]
                rt_mb = ret[idx]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.amp_enabled):
                    logits = self.net.policy(ob).float()
                    val = self.net.critic(ob).float().squeeze(-1)
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(-1, ac[:, None]).squeeze(-1)
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
                ratio = (logp - lp_old).exp()
                pg = -torch.min(ratio * av, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * av).mean()
                vloss = F.mse_loss(val, rt_mb)
                loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    pg_acc += pg
                    vf_acc += vloss
                    ent_acc += entropy
                    cf_acc += ((ratio - 1.0).abs() > cfg.clip).to(torch.float32).mean()
                n_mb += 1
        inv = 1.0 / max(n_mb, 1)
        # Single GPU->CPU sync after all epochs!
        vals = torch.stack((pg_acc, vf_acc, ent_acc, cf_acc)).mul_(inv).tolist()
        return {"policy_loss": vals[0], "value_loss": vals[1], "entropy": vals[2], "clip_frac": vals[3]}

    # ------------------------------------------------------------------ loop
    def train_iteration(self):
        t0 = time.perf_counter()
        batches, stats = self.collect()
        t1 = time.perf_counter()
        info = self.update(batches)
        t2 = time.perf_counter()
        steps = sum(b[1].numel() for b in batches)
        self.total_steps += steps
        self.iteration += 1
        info.update(stats)
        info.update({"steps": self.total_steps, "sps": steps / (t2 - t0), "collect_s": t1 - t0, "update_s": t2 - t1})
        return info

    def save(self, path: str):
        torch.save({"net": self.net.state_dict(), "opt": self.opt.state_dict(), "cfg": self.cfg.__dict__,
                    "steps": self.total_steps, "iteration": self.iteration,
                    "ret_std": (self.ret_std.mean, self.ret_std.var, self.ret_std.count)}, path)

    def load(self, path: str):
        ck = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ck["net"])
        self.opt.load_state_dict(ck["opt"])
        self.total_steps, self.iteration = ck["steps"], ck["iteration"]
        self.ret_std.mean, self.ret_std.var, self.ret_std.count = ck["ret_std"]
