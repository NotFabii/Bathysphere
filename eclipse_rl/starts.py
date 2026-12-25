"""Start situations: lets matches begin with more than a kickoff, so that rare situations get trained too."""
from __future__ import annotations

from typing import Callable

import torch

from .sim import BALL_W, CAR_W, N_PADS

BALL_RADIUS = 91.25
CAR_Z = 17.01               # height of a car that stands on the ground
SIDE_WALL_X = 4096.0
BACK_WALL_Y = 5120.0
GRAVITY = 650.0


class Situation:
    """Helper to put together n start states, one per row of `states`. Every car starts on the ground with random boost,
    every pad is available. Unreal units; blue (the first half of the cars) plays towards +y."""

    def __init__(self, n: int, n_cars: int, device="cuda"):
        self.n, self.n_cars, self.device = n, n_cars, torch.device(device)
        self.states = torch.zeros(n, BALL_W + n_cars * CAR_W + N_PADS, device=self.device)
        self.ball = self.states[:, :BALL_W]                                              # pos, vel, spin
        self.cars = self.states[:, BALL_W:BALL_W + n_cars * CAR_W].view(n, n_cars, CAR_W)
        self.pads = self.states[:, BALL_W + n_cars * CAR_W:]
        self.pads.fill_(1.0)
        self.ball[:, 2] = BALL_RADIUS + 2.0
        self.cars[..., 2] = CAR_Z
        self.cars[..., 15] = self.rand(0, 100, n_cars)
        self.cars[..., 16:18] = 1.0                                                      # on the ground, has a flip
        self.cars[:, n_cars // 2:, 19] = 1.0
        self.face(torch.zeros(n, n_cars, 3, device=self.device))

    def rand(self, low: float, high: float, *shape: int) -> torch.Tensor:
        """[n, *shape] evenly distributed random numbers."""
        return low + (high - low) * torch.rand(self.n, *shape, device=self.device)

    def sign(self, *shape: int) -> torch.Tensor:
        """[n, *shape] random -1 or 1."""
        return torch.randint(0, 2, (self.n, *shape), device=self.device) * 2.0 - 1.0

    def place(self, cars: slice, x: torch.Tensor, y: torch.Tensor):
        """Puts cars on the ground, inside the walls."""
        self.cars[:, cars, 0] = x.clamp(-3700, 3700)
        self.cars[:, cars, 1] = y.clamp(-4800, 4800)

    def face(self, target: torch.Tensor, spread: float = 0.0):
        """Turns all cars on the ground towards target [n, n_cars, 3], up to `spread` radians off."""
        d = target - self.cars[..., 0:3]
        yaw = torch.atan2(d[..., 1], d[..., 0]) + self.rand(-spread, spread, self.n_cars)
        self.cars[..., 9:15] = torch.stack((yaw.cos(), yaw.sin(), 0 * yaw, 0 * yaw, 0 * yaw, 0 * yaw + 1), -1)

    def drive(self, low: float, high: float):
        """Lets all cars drive forward at a random speed."""
        self.cars[..., 3:6] = self.cars[..., 9:12] * self.rand(low, high, self.n_cars, 1)

    def ball_target(self) -> torch.Tensor:
        """The ball position as a target for face()."""
        return self.ball[:, None, 0:3].expand(-1, self.n_cars, 3)

    def valid(self) -> torch.Tensor:
        """[n] True where nothing overlaps and everything is inside the arena."""
        ball, cars = self.ball[:, 0:3], self.cars[..., 0:3]
        dist = torch.cdist(cars, cars) + torch.eye(self.n_cars, device=self.device) * 1e6
        gap = ball[:, None] - cars
        on_roof = (gap[..., :2].norm(dim=-1) < 60) & (gap[..., 2] > 130)
        ok = (dist.amin((1, 2)) > 250) & ((gap.norm(dim=-1) > 180) | on_roof).all(1)
        for p, room in ((ball[:, None], 95.0), (cars, 280.0)):          # cut off corners, and curves at the walls
            x, y = p[..., 0].abs(), p[..., 1].abs()
            ok &= ((x + y < 8064 - 1.5 * room) & (y < BACK_WALL_Y - room)).all(1)
        return ok


def _random(s: Situation):
    """Ball and cars anywhere on the field, some of the cars in the air."""
    C = s.n_cars
    s.ball[:, 0], s.ball[:, 1] = s.rand(-3800, 3800), s.rand(-4900, 4900)
    s.ball[:, 2] = torch.where(s.rand(0, 1) < 0.5, s.ball[:, 2], s.rand(100, 1800))
    s.ball[:, 3:6] = s.rand(-1, 1, 3) * s.rand(0, 2000, 1)
    s.ball[:, 5].mul_(0.5)
    s.ball[:, 6:9] = s.rand(-3, 3, 3)
    s.place(slice(None), s.rand(-3700, 3700, C), s.rand(-4800, 4800, C))
    s.face(s.ball_target(), spread=3.14159)
    s.drive(0, 2000)
    air = s.rand(0, 1, C) < 0.3
    fwd = torch.nn.functional.normalize(torch.randn(s.n, C, 3, device=s.device), dim=-1)
    up = torch.randn(s.n, C, 3, device=s.device)
    up = torch.nn.functional.normalize(up - (up * fwd).sum(-1, keepdim=True) * fwd, dim=-1)
    flying = s.cars.clone()
    flying[..., 2] = s.rand(200, 1700, C)
    flying[..., 3:6] = s.rand(-1200, 1200, C, 3)
    flying[..., 6:9] = s.rand(-3, 3, C, 3)
    flying[..., 9:12], flying[..., 12:15] = fwd, up
    flying[..., 16] = 0.0
    flying[..., 17] = (s.rand(0, 1, C) < 0.5).float()
    s.cars.copy_(torch.where(air[..., None], flying, s.cars))
    s.pads.copy_((s.rand(0, 1, N_PADS) < 0.75).float())


def _air(s: Situation):
    """The ball flies high through midfield, the cars come from their own half."""
    C, half = s.n_cars, s.n_cars // 2
    s.ball[:, 0], s.ball[:, 1] = s.rand(-2500, 2500), s.rand(-2500, 2500)
    s.ball[:, 2] = s.rand(700, 1500)
    s.ball[:, 3:5] = s.rand(-700, 700, 2)
    s.ball[:, 5] = s.rand(0, 600)
    for cars, side in ((slice(0, half), -1.0), (slice(half, C), 1.0)):
        s.place(cars, s.ball[:, 0:1] + s.rand(-1500, 1500, half), s.ball[:, 1:2] + side * s.rand(900, 2600, half))
    s.face(s.ball_target(), spread=0.4)
    s.drive(500, 1800)
    s.cars[..., 15] = s.rand(40, 100, C)


def _wall(s: Situation):
    """The ball rolls up a side wall, the cars drive towards it."""
    C, half = s.n_cars, s.n_cars // 2
    side = s.sign()
    s.ball[:, 0] = side * (SIDE_WALL_X - BALL_RADIUS - 3.0)
    s.ball[:, 1] = s.rand(-2500, 2500)
    s.ball[:, 2] = s.rand(400, 900)
    s.ball[:, 3] = side * 50.0
    s.ball[:, 4] = s.rand(-700, 700)
    s.ball[:, 5] = s.rand(200, 900)
    for cars, own in ((slice(0, half), -1.0), (slice(half, C), 1.0)):
        s.place(cars, side[:, None] * s.rand(800, 3000, half), s.ball[:, 1:2] + own * s.rand(300, 2200, half))
    s.face(s.ball_target(), spread=0.3)
    s.drive(600, 1800)
    s.cars[..., 15] = s.rand(30, 100, C)


def _shot(s: Situation):
    """Blue has just shot on the orange goal, orange has to save it."""
    C, half = s.n_cars, s.n_cars // 2
    s.ball[:, 0], s.ball[:, 1] = s.rand(-2500, 2500), s.rand(-500, 2500)
    s.ball[:, 2] = s.rand(BALL_RADIUS + 5, 800)
    goal = torch.stack((s.rand(-700, 700), torch.full((s.n,), BACK_WALL_Y, device=s.device), s.rand(150, 500)), -1)
    d = goal - s.ball[:, 0:3]
    t = d[:, :2].norm(dim=-1) / s.rand(1400, 2800)                  # flight time without air drag
    s.ball[:, 3:6] = d / t[:, None]
    s.ball[:, 5] += 0.5 * GRAVITY * t
    s.ball[:, 6:9] = s.rand(-3, 3, 3)
    s.place(slice(0, half), s.ball[:, 0:1] + s.rand(-600, 600, half), s.ball[:, 1:2] - s.rand(400, 2000, half))
    s.place(slice(half, C), s.rand(-1800, 1800, half), s.rand(3600, 4800, half))
    s.face(s.ball_target(), spread=0.6)
    s.drive(0, 1400)


def _dribble(s: Situation):
    """A blue car carries the ball on its roof, orange defends."""
    C, half = s.n_cars, s.n_cars // 2
    s.place(slice(0, half), s.rand(-2500, 2500, half), s.rand(-3000, 1500, half))
    s.place(slice(half, C), s.rand(-2000, 2000, half), s.rand(3000, 4800, half))
    s.ball[:, 0:2] = s.cars[:, 0, 0:2]
    goal = torch.zeros(s.n, C, 3, device=s.device)
    goal[..., 1] = BACK_WALL_Y
    s.face(goal, spread=0.3)
    s.cars[:, half:, 9:12] = _towards(s.cars[:, half:, 0:3], s.ball[:, None, 0:3])
    s.drive(600, 1300)
    s.ball[:, 0:2] += s.cars[:, 0, 9:11] * s.rand(0, 25, 1)
    s.ball[:, 2] = CAR_Z + 40.0 + BALL_RADIUS + 5.0
    s.ball[:, 3:6] = s.cars[:, 0, 3:6]
    s.cars[..., 15] = s.rand(20, 100, C)


def _towards(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = (b - a) * torch.tensor([1.0, 1.0, 0.0], device=a.device)
    return torch.nn.functional.normalize(d, dim=-1)


SITUATIONS: dict[str, Callable[[Situation], None]] = {
    "random": _random, "air": _air, "wall": _wall, "shot": _shot, "dribble": _dribble}


def swap_sides(states: torch.Tensor, n_cars: int) -> torch.Tensor:
    """The same states with the roles of blue and orange exchanged."""
    from .env import _pad_mirror_index
    out = states.clone()
    turn = torch.tensor([-1.0, -1.0, 1.0], device=states.device)
    out[:, :BALL_W] *= turn.repeat(3)
    cars = states[:, BALL_W:BALL_W + n_cars * CAR_W].view(-1, n_cars, CAR_W).roll(n_cars // 2, 1).clone()
    cars[..., 0:15] *= turn.repeat(5)
    cars[..., 19] = 1.0 - cars[..., 19]
    out[:, BALL_W:BALL_W + n_cars * CAR_W] = cars.reshape(len(states), -1)
    out[:, BALL_W + n_cars * CAR_W:] = states[:, BALL_W + n_cars * CAR_W:][:, _pad_mirror_index().to(states.device)]
    return out


class Starts:
    """How often a match starts with which situation; the rest starts with a kickoff.

        Env(..., starts=Starts(air=0.2, wall=0.1, shot=0.1))                # 60% kickoffs
        Env(..., starts=Starts(air=0.2, mine=(0.1, my_function)))           # my_function(Situation) fills in the states
        Env(..., starts=Starts(replays=(0.3, states)))                      # states [K, width], see Sim.state

    Ready-made: random, air, wall, shot, dribble. The states are made in advance (`pool` of them) and drawn at random,
    which costs almost nothing during training. In every second one, blue and orange have swapped roles.
    """

    def __init__(self, pool: int = 32768, **shares):
        if pool < 1:
            raise ValueError("pool must be at least 1")
        self.pool, self.parts = pool, []
        for name, value in shares.items():
            share, source = value if isinstance(value, tuple) else (value, SITUATIONS.get(name))
            if source is None:
                raise ValueError(f"unknown situation {name!r}; ready-made are {', '.join(SITUATIONS)}, "
                                 f"your own ones are {name}=(share, function or states)")
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"the share of {name} must be between 0 and 1")
            if share > 0:
                self.parts.append((name, float(share), source))
        self.share = sum(p[1] for p in self.parts)
        if self.share > 1.0 + 1e-6:
            raise ValueError("the shares add up to more than 1")

    @staticmethod
    def parse(text: str) -> "Starts":
        """From the command line: 'air=0.2,wall=0.1'."""
        try:
            return Starts(**{k.strip(): float(v) for k, v in (part.split("=") for part in text.split(","))})
        except (TypeError, ValueError) as e:
            raise ValueError(f"cannot read start situations from {text!r}: {e}") from None

    def build(self, n_cars: int, device) -> torch.Tensor:
        """[pool, width] states, each situation as often as its share."""
        out = []
        for i, (name, share, source) in enumerate(self.parts):
            n = max(1, round(self.pool * share / self.share))
            out.append(self._make(name, source, n, n_cars, device))
        return torch.cat(out)

    def _make(self, name, source, n, n_cars, device):
        width = BALL_W + n_cars * CAR_W + N_PADS
        if isinstance(source, torch.Tensor):
            if source.dim() != 2 or source.shape[1] != width or len(source) == 0:
                raise ValueError(f"{name}: expected states [K, {width}] for {n_cars} cars, got {tuple(source.shape)}")
            states = source.to(device=device, dtype=torch.float32)
            states = states[torch.randint(len(states), (n,), device=device)]
        else:
            found, count = [], 0
            for _ in range(100):
                s = Situation(n, n_cars, device)
                source(s)
                found.append(s.states[s.valid() if source in SITUATIONS.values() else slice(None)])
                count += len(found[-1])
                if count >= n:
                    break
            else:
                raise RuntimeError(f"{name}: no valid states")
            states = torch.cat(found)[:n]
        if not bool(torch.isfinite(states).all()):
            raise ValueError(f"{name}: the states contain nan or inf")
        swap = torch.rand(n, 1, device=device) < 0.5
        return torch.where(swap, swap_sides(states, n_cars), states)
