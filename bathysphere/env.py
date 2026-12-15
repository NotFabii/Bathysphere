"""Self-play environment on top of the simulator: observations, actions, rewards, episode handling.

Fully GPU-resident with zero per-step host synchronizations (no .any() / boolean-mask index_put syncs) and
vectorized observation/reward builders. Replace any part with your own ObsBuilder / ActionParser / RewardFn.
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
    """Vectorized per-car observation, always seen from the car's own team side (orange is mirrored).

    [ball pos, vel, angvel] [previous action] [pads] [self] [teammates...] [opponents...]
    with car = pos, forward, up, vel, angvel, boost, on_ground, has_flip, is_demoed. Missing cars (smaller modes) are
    zero, so one network can play 1v1, 2v2 and 3v3.
    """

    POS = 1.0 / 2300.0
    VEL = 1.0 / 2300.0
    ANG = 1.0 / math.pi
    CAR = 19

    def __init__(self, max_team_size: int = 3, device="cuda"):
        self.max_team = max_team_size
        self.device = torch.device(device)
        self.mirror = _pad_mirror_index().to(self.device)
        self._flip_car = torch.tensor(
            [-self.POS, -self.POS, self.POS,
             -1.0, -1.0, 1.0,
             -1.0, -1.0, 1.0,
             -self.VEL, -self.VEL, self.VEL,
             -self.ANG, -self.ANG, self.ANG,
             0.01, 1.0, 1.0, 1.0],
            device=self.device, dtype=torch.float32,
        )
        self._norm_car = torch.tensor(
            [self.POS, self.POS, self.POS,
             1.0, 1.0, 1.0,
             1.0, 1.0, 1.0,
             self.VEL, self.VEL, self.VEL,
             self.ANG, self.ANG, self.ANG,
             0.01, 1.0, 1.0, 1.0],
            device=self.device, dtype=torch.float32,
        )
        self._ball_norm = torch.tensor(
            [self.POS, self.POS, self.POS, self.VEL, self.VEL, self.VEL, self.ANG, self.ANG, self.ANG],
            device=self.device, dtype=torch.float32,
        )
        self._ball_flip = torch.tensor(
            [-self.POS, -self.POS, self.POS, -self.VEL, -self.VEL, self.VEL, -self.ANG, -self.ANG, self.ANG],
            device=self.device, dtype=torch.float32,
        )
        self._order_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def size(self, n_actions_dims: int = 8) -> int:
        return 9 + n_actions_dims + 34 + self.CAR * (2 * self.max_team)

    def _get_order(self, C: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Precompute [C, 2 * max_team] gather index into [2*C + 1] (0..C-1 blue view, C..2C-1 orange view, 2C zero)."""
        if C not in self._order_cache:
            half = C // 2
            zero_slot = 2 * C
            rows = []
            orange_flags = []
            for a in range(C):
                is_orange = a >= half
                orange_flags.append(is_orange)
                base = C if is_orange else 0
                mates = [base + c for c in range(C) if c != a and (c >= half) == is_orange]
                opps = [base + c for c in range(C) if (c >= half) != is_orange]
                row = [base + a] + mates + [zero_slot] * (self.max_team - 1 - len(mates))
                row += opps + [zero_slot] * (self.max_team - len(opps))
                rows.append(row)
            idx = torch.tensor(rows, dtype=torch.long, device=self.device)  # [C, 2*max_team]
            is_or = torch.tensor(orange_flags, dtype=torch.bool, device=self.device)  # [C]
            self._order_cache[C] = (idx, is_or)
        return self._order_cache[C]

    def __call__(self, s: State, prev_action: torch.Tensor) -> torch.Tensor:
        """Returns [N * C, obs] (agent a = sim * C + car) in fully vectorized GPU ops."""
        N, C = s.boost.shape
        gather_idx, is_orange = self._get_order(C)  # [C, S], [C]

        # Ball [N, 9] -> blue & orange views -> [N, C, 9]
        raw_ball = torch.cat((s.ball_pos, s.ball_vel, s.ball_ang), dim=-1)  # [N, 9]
        ball_b = raw_ball * self._ball_norm
        ball_o = raw_ball * self._ball_flip
        ball = torch.where(is_orange[None, :, None], ball_o[:, None, :], ball_b[:, None, :])  # [N, C, 9]

        # Pads [N, 34] -> blue & orange mirrored -> [N, C, 34]
        pads_o = s.pads.index_select(1, self.mirror)
        pads = torch.where(is_orange[None, :, None], pads_o[:, None, :], s.pads[:, None, :])  # [N, C, 34]

        # Cars [N, C, 19] -> build [N, 2*C + 1, 19] (blue view, orange view, zero padding slot) once!
        raw_cars = torch.cat((
            s.car_pos, s.car_forward, s.car_up, s.car_vel, s.car_ang,
            s.boost.unsqueeze(-1), s.on_ground.unsqueeze(-1),
            s.has_flip.unsqueeze(-1), s.is_demoed.unsqueeze(-1),
        ), dim=-1)  # [N, C, 19]
        cars_b = raw_cars * self._norm_car
        cars_o = raw_cars * self._flip_car
        zeros = raw_cars.new_zeros((N, 1, self.CAR))
        pool = torch.cat((cars_b, cars_o, zeros), dim=1)  # [N, 2*C + 1, 19]
        per_agent = pool.index_select(1, gather_idx.reshape(-1)).view(N, C, -1)  # [N, C, 2*max_team*19]

        return torch.cat((ball, prev_action, pads, per_agent), dim=-1).reshape(N * C, -1)


# ------------------------------------------------------------------------------------------------ rewards
class DefaultReward:
    """Fast vectorized shaping: goals, touches, moving to the ball, ball moving to the opponent goal."""

    def __init__(self, w_goal=10.0, w_touch=1.0, w_vel_to_ball=0.2, w_ball_to_goal=0.5, w_face_ball=0.0):
        self.w_goal, self.w_touch = w_goal, w_touch
        self.w_vel_to_ball, self.w_ball_to_goal, self.w_face_ball = w_vel_to_ball, w_ball_to_goal, w_face_ball
        self._sign_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _sign(self, C: int, device: torch.device) -> torch.Tensor:
        key = (C, device)
        if key not in self._sign_cache:
            half = C // 2
            self._sign_cache[key] = torch.tensor([1.0] * half + [-1.0] * (C - half), device=device, dtype=torch.float32)
        return self._sign_cache[key]

    def __call__(self, s: State, goal: torch.Tensor) -> torch.Tensor:
        """Returns [N, C] with zero temporary stack/zeros_like allocations."""
        N, C = s.boost.shape
        sign = self._sign(C, s.boost.device)[None, :]  # [1, C]: +1 blue, -1 orange

        # Goal reward: +w_goal for scoring team, -w_goal for conceded
        goal_diff = (goal == 1).to(torch.float32) - (goal == 2).to(torch.float32)  # [N]: +1 blue, -1 orange
        r = (self.w_goal * goal_diff[:, None]) * sign
        if self.w_touch:
            r = r + self.w_touch * s.touched

        if self.w_vel_to_ball or self.w_face_ball:
            to_ball = s.ball_pos[:, None, :] - s.car_pos
            inv_dist = torch.rsqrt((to_ball * to_ball).sum(dim=-1).clamp_min(1.0))  # [N, C]
            if self.w_vel_to_ball:
                r = r + (self.w_vel_to_ball / CAR_MAX_SPEED) * ((s.car_vel * to_ball).sum(dim=-1) * inv_dist)
            if self.w_face_ball:
                r = r + self.w_face_ball * ((s.car_forward * to_ball).sum(dim=-1) * inv_dist)

        if self.w_ball_to_goal:
            bp = s.ball_pos
            bv = s.ball_vel
            dx = -bp[:, 0:1]                                      # [N, 1]
            dy = BACK_WALL_Y * sign - bp[:, 1:2]                  # [N, C]
            dz = (GOAL_HEIGHT * 0.5) - bp[:, 2:3]                 # [N, 1]
            inv_gn = torch.rsqrt((dx * dx + dy * dy + dz * dz).clamp_min(1.0))
            dot_bg = bv[:, 0:1] * dx + bv[:, 1:2] * dy + bv[:, 2:3] * dz
            r = r + (self.w_ball_to_goal / BALL_MAX_SPEED) * (dot_bg * inv_gn)
        return r


# ------------------------------------------------------------------------------------------------ environment
class Env:
    """Self-play: every car is an agent. Agent a = sim * n_cars + car.

    An episode ends with a goal (terminal) or after `timeout_seconds` without a goal (truncated).
    Runs completely asynchronously on the GPU with zero host synchronizations per step.
    """

    def __init__(self, mesh_dir: str, n_sims: int, team_size: int = 1, tick_skip: int = 8, seed: int = 0,
                 timeout_seconds: float = 300.0, obs_builder=None, action_parser=None, reward_fn=None,
                 device="cuda", body: int | str = "octane"):
        self.sim = Sim(mesh_dir, n_sims, 2 * team_size, tick_skip, seed, device, body=body)
        self.device = torch.device(device)
        self.n_sims, self.n_cars = n_sims, 2 * team_size
        self.n_agents = n_sims * self.n_cars
        self.actions = action_parser or LookupTableAction(device)
        self.obs_builder = obs_builder or DefaultObs(device=device)
        self.reward_fn = reward_fn or DefaultReward()
        self.max_steps = int(timeout_seconds * 120 / tick_skip)
        self.steps = torch.zeros(n_sims, dtype=torch.int32, device=self.device)
        self.prev_action = torch.zeros(n_sims, self.n_cars, 8, device=self.device)
        self._steps_since_reset = 0

    @property
    def obs_size(self) -> int:
        return self.obs_builder.size()

    def reset(self) -> torch.Tensor:
        s = self.sim.reset()
        self.steps.zero_()
        self.prev_action.zero_()
        self._steps_since_reset = 0
        return self.obs_builder(s, self.prev_action)

    def step(self, action_idx: torch.Tensor):
        """action_idx: [n_agents] long. Returns obs [A, obs], reward [A], terminal [A], truncated [A], goal [N]."""
        ctl = self.actions(action_idx).view(self.n_sims, self.n_cars, 8)
        goal = self.sim.step(ctl)
        s = self.sim.export()
        reward = self.reward_fn(s, goal)
        self.prev_action.copy_(ctl)
        self.steps.add_(1)
        self._steps_since_reset += 1
        terminal = goal > 0
        truncated = (self.steps >= self.max_steps) & ~terminal
        # Never call truncated.any() (which forces a GPU->CPU sync every step!):
        # before max_steps no sim can truncate; afterwards launch masked reset unconditionally (~3 us when empty).
        if self._steps_since_reset >= self.max_steps:
            s = self.sim.reset(truncated)
        done = terminal | truncated
        # Use masked_fill_ instead of boolean indexing (self.steps[done]=0 calls aten::nonzero and syncs GPU!)
        self.steps.masked_fill_(done, 0)
        self.prev_action.masked_fill_(done[:, None, None], 0.0)
        obs = self.obs_builder(s, self.prev_action)
        term_a = terminal[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        trunc_a = truncated[:, None].expand(self.n_sims, self.n_cars).reshape(-1)
        return obs, reward.reshape(-1), term_a, trunc_a, goal
