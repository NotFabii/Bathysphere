"""A minimal PPO learner that keeps the whole loop on the GPU (sim -> obs -> policy -> sim, no CPU copies).

Baseline on purpose: separate MLP policy and critic, GAE, clipped objective, return normalisation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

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
        logits = self.policy(obs)
        if deterministic:
            a = logits.argmax(-1)
        else:
            a = torch.multinomial(F.softmax(logits, -1), 1).squeeze(-1)
        logp = F.log_softmax(logits, -1).gather(-1, a[:, None]).squeeze(-1)
        return a, logp

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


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
        self.mean = self.mean + delta * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + delta ** 2 * self.count * b_n / tot) / tot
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
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)
        self.ret_std = RunningStd(self.device)
        self.obs = [e.reset() for e in envs]
        self.ret_acc = [torch.zeros(e.n_agents, device=self.device) for e in envs]
        n_agents = sum(e.n_agents for e in envs)
        self.horizon = max(1, -(-cfg.batch_size // n_agents))
        self.total_steps = 0
        self.iteration = 0

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self):
        T = self.horizon
        batches, stats = [], {"reward": 0.0, "goals": 0, "touches": 0.0, "episodes": 0}
        for k, env in enumerate(self.envs):
            A = env.n_agents
            obs_buf = torch.empty(T, A, env.obs_size, device=self.device)
            act_buf = torch.empty(T, A, dtype=torch.long, device=self.device)
            logp_buf = torch.empty(T, A, device=self.device)
            val_buf = torch.empty(T + 1, A, device=self.device)
            rew_buf = torch.empty(T, A, device=self.device)
            done_buf = torch.empty(T, A, device=self.device)
            obs = self.obs[k]
            for t in range(T):
                a, logp = self.net.act(obs)
                obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a, logp, self.net.value(obs)
                obs, r, term, trunc, goal = env.step(a)
                done = (term | trunc).float()
                rew_buf[t], done_buf[t] = r, done
                # discounted return for reward scaling
                self.ret_acc[k] = self.ret_acc[k] * self.cfg.gamma * (1 - done) + r
                self.ret_std.update(self.ret_acc[k])
                stats["goals"] += int((goal > 0).sum())
                stats["touches"] += float(env.sim.view().touched.sum())
                stats["episodes"] += int((term | trunc).sum()) // env.n_cars
            val_buf[T] = self.net.value(obs)
            self.obs[k] = obs
            stats["reward"] += float(rew_buf.mean()) / len(self.envs)
            batches.append((obs_buf, act_buf, logp_buf, val_buf, rew_buf / self.ret_std.std, done_buf))
        return batches, stats

    def gae(self, val, rew, done):
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        last = torch.zeros_like(rew[0])
        for t in reversed(range(T)):
            nonterm = 1 - done[t]
            delta = rew[t] + self.cfg.gamma * val[t + 1] * nonterm - val[t]
            last = delta + self.cfg.gamma * self.cfg.gae_lambda * nonterm * last
            adv[t] = last
        return adv, adv + val[:-1]

    # ------------------------------------------------------------------ update
    def update(self, batches):
        cfg = self.cfg
        obs, act, logp_old, adv, ret = [], [], [], [], []
        for o, a, lp, v, r, d in batches:
            ad, rt = self.gae(v, r, d)
            obs.append(o.flatten(0, 1)); act.append(a.flatten()); logp_old.append(lp.flatten())
            adv.append(ad.flatten()); ret.append(rt.flatten())
        obs, act, logp_old = torch.cat(obs), torch.cat(act), torch.cat(logp_old)
        adv, ret = torch.cat(adv), torch.cat(ret)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = obs.shape[0]
        info = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "clip_frac": 0.0}
        n_mb = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, cfg.minibatch_size):
                idx = perm[i:i + cfg.minibatch_size]
                logits = self.net.policy(obs[idx])
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(-1, act[idx, None]).squeeze(-1)
                entropy = -(logp_all.exp() * logp_all).sum(-1).mean()
                ratio = (logp - logp_old[idx]).exp()
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
                vloss = F.mse_loss(self.net.value(obs[idx]), ret[idx])
                loss = pg + cfg.vf_coef * vloss - cfg.ent_coef * entropy
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg.max_grad_norm)
                self.opt.step()
                info["policy_loss"] += pg.item(); info["value_loss"] += vloss.item(); info["entropy"] += entropy.item()
                info["clip_frac"] += ((ratio - 1).abs() > cfg.clip).float().mean().item()
                n_mb += 1
        return {k: v / max(n_mb, 1) for k, v in info.items()}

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
