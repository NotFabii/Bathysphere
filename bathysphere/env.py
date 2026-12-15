"""Self-play environment on top of the simulator: observations, actions, rewards, episode handling.

Everything here is a deliberately plain baseline (the usual RLGym-style defaults). Replace any part with your own:
subclass or pass your own ObsBuilder / ActionParser / RewardFn to Env.
"""
from __future__ import annotations

import math

import torch

from .sim import PAD_POSITIONS, Sim, State

BACK_WALL_Y = 5120.0
GOAL_HEIGHT = 642.775
CAR_MAX_SPEED = 2300.0
BALL_MAX_SPEED = 6000.0


# ------------------------------------------------------------------------------------------------ actions
class LookupTableAction:
    """The common 90-entry discrete action table (same layout as RLGym's LookupTableAction)."""

    def __init__(self, device="cuda"):
        actions = []
        for throttle in (-1, 0, 1):
            for steer in (-1, 0, 1):
                for boost in (0, 1):
                    for handbrake in (0, 1):
                        if boost == 1 and throttle != 1:
                            continue
                        actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
        for pitch in (-1, 0, 1):
            for yaw in (-1, 0, 1):
                for roll in (-1, 0, 1):
                    for jump in (0, 1):
                        for boost in (0, 1):
                            if jump == 1 and yaw != 0:
                                continue
                            if pitch == roll == jump == 0:
                                continue
                            handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                            actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
        self.table = torch.tensor(actions, dtype=torch.float32, device=device)

    @property
    def n(self) -> int:
        return self.table.shape[0]

    def __call__(self, idx: torch.Tensor) -> torch.Tensor:
        return self.table[idx]


# ------------------------------------------------------------------------------------------------ observations
def _pad_mirror_index() -> torch.Tensor:
    """Index of the pad at (-x, -y) for every pad (used to show orange the field from its own side)."""
    p = PAD_POSITIONS[:, :2]
    d = (p[:, None, :] + p[None, :, :]).abs().sum(-1)
    return d.argmin(1)


class DefaultObs:
    """Plain per-car observation, always seen from the car's own team side (orange is mirrored).

    [ball pos, vel, angvel] [previous action] [pads] [self] [teammates...] [opponents...]
    with car = pos, forward, up, vel, angvel, boost, on_ground, has_flip, is_demoed. Missing cars (smaller modes) are
    zero, so one network can play 1v1, 2v2 and 3v3.
    """

    POS = 1 / 2300
    VEL = 1 / 2300
    ANG = 1 / math.pi
    CAR = 19

    def __init__(self, max_team_size: int = 3, device="cuda"):
        self.max_team = max_team_size
        self.mirror = _pad_mirror_index().to(device)
        self.flip = torch.tensor([-1.0, -1.0, 1.0], device=device)

    def size(self, n_actions_dims: int = 8) -> int:
        return 9 + n_actions_dims + 34 + self.CAR * (2 * self.max_team)

    def _car(self, s: State, f: torch.Tensor) -> torch.Tensor:
        # f: [N, 1, 3] or [N, C, 3] per-agent mirror factor (broadcasts over cars)
        return torch.cat([s.car_pos * f * self.POS, s.car_forward * f, s.car_up * f, s.car_vel * f * self.VEL,
                          s.car_ang * f * self.ANG, (s.boost / 100)[..., None], s.on_ground[..., None],
                          s.has_flip[..., None], s.is_demoed[..., None]], -1)

    def __call__(self, s: State, prev_action: torch.Tensor) -> torch.Tensor:
        """Returns [N * C, obs] (agent a = sim * C + car)."""
        N, C = s.boost.shape
        orange = s.team.bool()                                                   # [N, C]
        f = torch.where(orange[..., None], self.flip, torch.ones_like(self.flip))  # [N, C, 3]
        ball = torch.cat([s.ball_pos[:, None] * f * self.POS, s.ball_vel[:, None] * f * self.VEL,
                          s.ball_ang[:, None] * f * self.ANG], -1)              # [N, C, 9]
        pads = torch.where(orange[..., None], s.pads[:, self.mirror][:, None], s.pads[:, None])  # [N, C, 34]
        out = [ball, prev_action, pads]
        half = C // 2
        for a in range(C):
            fa = f[:, a:a + 1]                                                    # [N, 1, 3]
            cars = self._car(s, fa)                                               # [N, C, 19] seen by agent a
            mates = [c for c in range(C) if c != a and (c < half) == (a < half)]
            opps = [c for c in range(C) if (c < half) != (a < half)]
            block = [cars[:, a]] + [cars[:, c] for c in mates]
            block += [torch.zeros_like(cars[:, a])] * (self.max_team - 1 - len(mates))
            block += [cars[:, c] for c in opps]
            block += [torch.zeros_like(cars[:, a])] * (self.max_team - len(opps))
            out_a = torch.cat(block, -1)                                          # [N, CAR * 2 * max_team]
            if a == 0:
                per_agent = torch.empty(N, C, out_a.shape[-1], device=out_a.device)
            per_agent[:, a] = out_a
        out.append(per_agent)
        return torch.cat(out, -1).reshape(N * C, -1)


# ------------------------------------------------------------------------------------------------ rewards
class DefaultReward:
    """A simple, widely used shaping: goals, touches, moving to the ball, ball moving to the opponent goal.

    The weights are chosen so that a fresh agent visibly learns to chase and hit the ball within ~10-20M steps;
    they are a starting point, not a tuned reward.
    """

    def __init__(self, w_goal=10.0, w_touch=1.0, w_vel_to_ball=0.2, w_ball_to_goal=0.5, w_face_ball=0.0):
        self.w_goal, self.w_touch = w_goal, w_touch
        self.w_vel_to_ball, self.w_ball_to_goal, self.w_face_ball = w_vel_to_ball, w_ball_to_goal, w_face_ball

    def __call__(self, s: State, goal: torch.Tensor) -> torch.Tensor:
        """Returns [N, C]."""
        N, C = s.boost.shape
        orange = s.team.bool()
        sign = torch.where(orange, -1.0, 1.0)                                    # +y is the opponent side for blue
        r = torch.zeros(N, C, device=s.boost.device)
        # goal: +1 for the scoring team, -1 for the other
        scored_by_blue = (goal == 1).float()[:, None]
        scored_by_orange = (goal == 2).float()[:, None]
        r += self.w_goal * torch.where(orange, scored_by_orange - scored_by_blue, scored_by_blue - scored_by_orange)
        r += self.w_touch * s.touched
        to_ball = s.ball_pos[:, None] - s.car_pos
        dist = to_ball.norm(dim=-1, keepdim=True).clamp_min(1.0)
        r += self.w_vel_to_ball * ((s.car_vel * to_ball / dist).sum(-1) / CAR_MAX_SPEED)
        if self.w_face_ball:
            r += self.w_face_ball * (s.car_forward * to_ball / dist).sum(-1)
        goal_y = BACK_WALL_Y * sign                                                # opponent goal
        to_goal = torch.stack([torch.zeros_like(goal_y), goal_y - s.ball_pos[:, None, 1].expand(N, C),
                               torch.full_like(goal_y, GOAL_HEIGHT / 2) - s.ball_pos[:, None, 2].expand(N, C)], -1)
        to_goal = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1.0)
        r += self.w_ball_to_goal * ((s.ball_vel[:, None] * to_goal).sum(-1) / BALL_MAX_SPEED)
        return r


# ------------------------------------------------------------------------------------------------ environment
class Env:
    """Self-play: every car is an agent. Agent a = sim * n_cars + car.

    An episode ends with a goal (terminal) or after `timeout_seconds` without a goal (truncated).
    """

    def __init__(self, mesh_dir: str, n_sims: int, team_size: int = 1, tick_skip: int = 8, seed: int = 0,
                 timeout_seconds: float = 300.0, obs_builder=None, action_parser=None, reward_fn=None, device="cuda"):
        self.sim = Sim(mesh_dir, n_sims, 2 * team_size, tick_skip, seed, device)
        self.device = torch.device(device)
        self.n_sims, self.n_cars = n_sims, 2 * team_size
        self.n_agents = n_sims * self.n_cars
        self.actions = action_parser or LookupTableAction(device)
        self.obs_builder = obs_builder or DefaultObs(device=device)
        self.reward_fn = reward_fn or DefaultReward()
        self.max_steps = int(timeout_seconds * 120 / tick_skip)
        self.steps = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
        self.prev_action = torch.zeros(n_sims, self.n_cars, 8, device=self.device)

    @property
    def obs_size(self) -> int:
        return self.obs_builder.size()

    def reset(self) -> torch.Tensor:
        s = self.sim.reset()
        self.steps.zero_()
        self.prev_action.zero_()
        return self.obs_builder(s, self.prev_action)

    def step(self, action_idx: torch.Tensor):
        """action_idx: [n_agents] long. Returns obs [A, obs], reward [A], terminal [A], truncated [A], goal [N]."""
        ctl = self.actions(action_idx).view(self.n_sims, self.n_cars, 8)
        goal = self.sim.step(ctl).clone()
        s = self.sim.export()
        reward = self.reward_fn(s, goal)
        self.prev_action.copy_(ctl)
        self.steps += 1
        terminal = goal > 0
        truncated = (self.steps >= self.max_steps) & ~terminal
        if truncated.any():
            s = self.sim.reset(truncated)
        done = terminal | truncated
        self.steps[done] = 0
        self.prev_action[done] = 0
        obs = self.obs_builder(s, self.prev_action)
        rep = lambda x: x[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        return obs, reward.reshape(-1), rep(terminal), rep(truncated), goal
