"""The trained agent without PyTorch: turns an RLBot game packet into controls. Needs only numpy.

Builds the same observation as bathysphere.DefaultObs. If you trained with your own observations or actions, change
Agent.observe() and Agent.act() to match them.
"""
import json
import math
import os

import numpy as np

POS, VEL, ANG = 1 / 2300, 1 / 2300, 1 / math.pi


def axes(rotation):
    """Forward and up vector of a car."""
    cp, sp = math.cos(rotation.pitch), math.sin(rotation.pitch)
    cy, sy = math.cos(rotation.yaw), math.sin(rotation.yaw)
    cr, sr = math.cos(rotation.roll), math.sin(rotation.roll)
    return (cp * cy, cp * sy, sp), (-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr)


def vec(v):
    return v.x, v.y, v.z


class Agent:
    def __init__(self, folder: str):
        with open(os.path.join(folder, "agent.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        with np.load(os.path.join(folder, "policy.npz")) as data:
            self.layers = [(data[f"weight{i}"], data[f"bias{i}"]) for i in range(self.info["layers"])]
            self.table, self.pads = data["actions"], data["pads"]
        self.max_team = self.info["max_team_size"]
        self.random = np.random.default_rng()
        self.pad_order = None
        self.start()

    def start(self):
        """At every kickoff."""
        self.controls = np.zeros(8, np.float32)     # throttle steer pitch yaw roll jump boost handbrake
        self.next_frame = None

    def set_field(self, field_info):
        """RLBot lists the boost pads in its own order: find the training order by position."""
        there = np.array([(p.location.x, p.location.y) for p in field_info.boost_pads], np.float32).reshape(-1, 2)
        if len(there) < len(self.pads):
            raise RuntimeError(f"this map has {len(there)} boost pads instead of {len(self.pads)}; use a standard Soccar map")
        dist = np.linalg.norm(self.pads[:, None, :2] - there[None], axis=-1)
        if dist.min(1).max() > 200:
            raise RuntimeError("the boost pads are not where they are on a standard Soccar map")
        self.pad_order = dist.argmin(1)
        self.pad_order_mirrored = np.linalg.norm(-self.pads[:, None, :2] - there[None], axis=-1).argmin(1)

    @staticmethod
    def on_ground(player):
        return str(player.air_state).split(".")[-1] == "OnGround"

    def has_flip(self, player):
        if self.on_ground(player):
            return True
        used = player.has_dodged or player.has_double_jumped
        return not used and (not player.has_jumped or player.dodge_timeout > 0)

    def observe(self, packet, index):
        """Everything from the view of the own team: orange sees the field turned by 180 degrees."""
        me = packet.players[index]
        turn = np.array((-1, -1, 1) if me.team == 1 else (1, 1, 1), np.float32)

        def car(p):
            forward, up = axes(p.physics.rotation)
            return np.concatenate((
                np.multiply(vec(p.physics.location), turn) * POS, np.multiply(forward, turn), np.multiply(up, turn),
                np.multiply(vec(p.physics.velocity), turn) * VEL, np.multiply(vec(p.physics.angular_velocity), turn) * ANG,
                (p.boost * 0.01, self.on_ground(p), self.has_flip(p), p.demolished_timeout >= 0)))

        def group(players, slots):
            """At most `slots` cars, the ones closest to us if there are more. Empty slots are zero."""
            if len(players) > slots:
                here = np.array(vec(me.physics.location))
                near = sorted(range(len(players)), key=lambda i: np.linalg.norm(np.array(vec(players[i].physics.location)) - here))
                players = [players[i] for i in sorted(near[:slots])]
            return [car(p) for p in players] + [np.zeros(19)] * (slots - len(players))

        ball = packet.balls[0].physics
        order = self.pad_order_mirrored if me.team == 1 else self.pad_order
        mates = [p for i, p in enumerate(packet.players) if i != index and p.team == me.team]
        opponents = [p for p in packet.players if p.team != me.team]
        return np.concatenate((
            np.multiply(vec(ball.location), turn) * POS, np.multiply(vec(ball.velocity), turn) * VEL,
            np.multiply(vec(ball.angular_velocity), turn) * ANG, self.controls,
            [float(packet.boost_pads[i].is_active) for i in order], car(me),
            *group(mates, self.max_team - 1), *group(opponents, self.max_team))).astype(np.float32)

    def policy(self, obs):
        """Scores of all actions."""
        x = obs
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i + 1 < len(self.layers):
                x = np.maximum(x, 0)
        return x

    def act(self, packet, index):
        """Controls for this packet. Decides every `tick_skip` ticks, as in training, and keeps the keys in between."""
        frame = packet.match_info.frame_num
        if self.next_frame is not None and self.next_frame - self.info["tick_skip"] <= frame < self.next_frame:
            return self.controls
        if packet.balls:
            scores = self.policy(self.observe(packet, index))
            if self.info["deterministic"]:
                action = int(scores.argmax())
            else:
                p = np.exp(scores.astype(np.float64) - scores.max())
                action = int(self.random.choice(len(p), p=p / p.sum()))
            self.controls = self.table[action]
        self.next_frame = frame + self.info["tick_skip"]
        return self.controls
