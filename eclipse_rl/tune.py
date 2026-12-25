"""Finds the fastest settings for the GPU at hand by trying them out."""
from __future__ import annotations

import gc
import time
from dataclasses import replace
from typing import Callable

import torch

from .ppo import PPO, PPOConfig


def measure(make_envs: Callable[[int], list], n_sims: int, cfg: PPOConfig, seconds: float = 2.0) -> float:
    """Agent steps per second of a training with n_sims matches per env. 0 if the GPU memory is not enough."""
    ppo = envs = None
    try:
        envs = make_envs(n_sims)
        ppo = PPO(envs, cfg)
        for _ in range(3):                              # the first iterations record the CUDA graphs
            ppo.train_iteration()
        torch.cuda.synchronize()
        steps, t0 = 0, time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            ppo.train_iteration()
            steps += ppo.agent_steps
        torch.cuda.synchronize()
        return steps / (time.perf_counter() - t0)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" not in str(e).lower() and "cudaMalloc" not in str(e):
            raise
        return 0.0
    finally:
        for e in envs or []:
            e.sim.close()
        del ppo, envs
        gc.collect()
        torch.cuda.empty_cache()


def find_sims(make_envs: Callable[[int], list], cfg: PPOConfig, min_horizon: int = 16, min_gain: float = 0.03,
              seconds: float = 2.0, report: Callable[[int, float], None] | None = None) -> int:
    """Number of matches per env that trains fastest with cfg. make_envs(n) returns the envs with n matches each.

    Doubles the number until it brings less than min_gain more speed. min_horizon: fewest steps an iteration plays per
    match; with a fixed batch size more matches mean shorter pieces of a game, and very short ones teach less.
    The learning settings stay as they are, so the result only affects speed.
    """
    envs = make_envs(1)
    agents = sum(e.n_agents for e in envs)
    for e in envs:
        e.sim.close()
    most = max(1, cfg.batch_size // (agents * min_horizon))
    candidates = [n for n in (2 ** k for k in range(6, 18)) if n <= most] or [most]
    if most >= 1.25 * candidates[-1]:
        candidates.append(most // 64 * 64)
    best, best_speed = candidates[0], 0.0
    for n in candidates[max(0, len(candidates) - 5):]:
        speed = measure(make_envs, n, replace(cfg), seconds)
        if report:
            report(n, speed)
        if speed <= best_speed * (1.0 + min_gain):
            break
        best, best_speed = n, speed
    if best_speed == 0.0:
        raise RuntimeError("not enough GPU memory even for the smallest setting; use a smaller batch size")
    return best
