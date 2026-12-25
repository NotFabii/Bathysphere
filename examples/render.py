"""Renders a checkpoint from examples/train.py as a 3D clip: starts in one match and rises above hundreds of them.

    python examples/render.py --meshes path/to/collision_meshes --ckpt runs/default/ckpt_final.pt --out wall.webp

Needs Pillow (pip install pillow). Everything is simulated in one batch and drawn on the GPU with a small rasterizer in
PyTorch. The ending of --out picks the format: .webp looks better and is smaller, .gif works everywhere, and a folder
gets single .png files.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from bathysphere import Env, PPOConfig  # noqa: E402
from bathysphere.ppo import ActorCritic  # noqa: E402
from bathysphere.sim import PAD_POSITIONS  # noqa: E402

DEV = "cuda"
FPS, TICKS = 30, 4                                          # one frame every 4 physics ticks: real time
HX, HY, CORNER, GOAL_X, GOAL_Z, GOAL_Y = 4096.0, 5120.0, 1152.0, 893.0, 642.0, 6000.0
CELL_X, CELL_Y = 2 * HX + 2600, 2 * GOAL_Y + 2600           # one match and the gap to the next


def vec(*x):
    return torch.tensor(x, dtype=torch.float32, device=DEV)


def unit(v):
    return F.normalize(v, dim=-1)


def smooth(x, a, b):
    x = ((x - a) / (b - a)).clamp(0, 1) if torch.is_tensor(x) else min(1.0, max(0.0, (x - a) / (b - a)))
    return x * x * (3 - 2 * x)


BLUE, ORANGE = vec(0.03, 0.22, 1.0), vec(1.0, 0.24, 0.015)
SKY, SUN = vec(0.006, 0.010, 0.026), unit(vec(0.35, 0.25, 1.0))


# ---------------------------------------------------------------------------------------------------------- simulation
@torch.no_grad()
def simulate(args):
    """Plays all matches; returns one tensor per quantity with the frames in the first dimension."""
    ck = torch.load(args.ckpt, map_location=DEV)
    env = Env(args.meshes, args.cols * args.rows, team_size=args.team, tick_skip=1, seed=args.seed)
    net = ActorCritic(env.obs_size, env.actions.n, tuple(ck["cfg"].get("hidden", PPOConfig.hidden))).to(DEV)
    net.load_state_dict(ck["net"])
    torch.manual_seed(args.seed)
    obs, warm = env.reset(), int(args.warmup * 120)
    out, scored = [], torch.zeros(env.n_sims, dtype=torch.long, device=DEV)
    for t in range(warm + args.frames * TICKS):
        if t % 8 == 0:
            action, _ = net.act(obs)
        obs, _, _, _, goal = env.step(action)
        if t >= warm:
            scored = torch.maximum(scored, goal.long())
            if (t - warm) % TICKS == TICKS - 1:
                s = env.sim.view()
                boosting = (env.prev_action[..., 6] > 0.5) & (s.boost > 0) & (s.is_demoed < 0.5)
                out.append([x.clone() for x in (s.ball_pos, s.ball_vel, s.ball_ang, s.car_pos, s.car_forward, s.car_up,
                                                s.is_demoed > 0.5, boosting, s.pads, scored)])
                scored.zero_()
    names = ("ball", "vel", "ang", "car", "fwd", "up", "demo", "boost", "pads", "goal")
    return {k: torch.stack(v) for k, v in zip(names, zip(*out))}


# ---------------------------------------------------------------------------------------------------------- rasterizer
class Canvas:
    """Color and depth of one frame. Depth is stored as 1 / distance, so larger is closer."""
    CHUNK = 12_000_000

    def __init__(self, w, h, eye, target, fov):
        self.w, self.h, self.eye = w, h, eye
        fwd = unit(target - eye)
        right = unit(torch.linalg.cross(fwd, vec(0, 0, 1)))
        self.axes = torch.stack((right, torch.linalg.cross(right, fwd), fwd))
        self.f = 0.5 * w / math.tan(math.radians(fov) / 2)
        y, x = torch.meshgrid(torch.arange(h, device=DEV), torch.arange(w, device=DEV), indexing="ij")
        self.ray = torch.stack(((x + 0.5 - w / 2) / self.f, (h / 2 - y - 0.5) / self.f, torch.ones_like(x)), -1).view(-1, 3) @ self.axes
        self.color = torch.zeros(w * h, 3, device=DEV)
        self.depth = torch.zeros(w * h, device=DEV)

    def project(self, p):
        """World -> pixel x, pixel y, 1 / distance (0 behind the camera)."""
        q = (p - self.eye) @ self.axes.T
        inv = torch.where(q[..., 2] > 40, 1 / q[..., 2].clamp_min(1), 0.0)
        return torch.stack((self.w / 2 + self.f * q[..., 0] * inv, self.h / 2 - self.f * q[..., 1] * inv, inv), -1)

    def boxes(self, lo, hi, ok):
        """Yields (index of the box, x, y, pixel) for all pixels in the screen boxes, in chunks."""
        size = torch.tensor([self.w, self.h], device=DEV)
        lo, hi = lo.floor().clamp_min(0).long(), torch.minimum(hi.ceil().long(), size - 1)
        n = (hi - lo + 1).clamp_min(0)
        count = n[:, 0] * n[:, 1] * ok
        idx = count.nonzero()[:, 0]
        if not len(idx):
            return
        ends = count[idx].cumsum(0)
        cuts = torch.searchsorted(ends, torch.arange(0, int(ends[-1]) + self.CHUNK, self.CHUNK, device=DEV)).unique().tolist()
        for a, b in zip(cuts, cuts[1:] + [len(idx)]):
            if b <= a:
                continue
            c = count[idx[a:b]]
            i = torch.repeat_interleave(idx[a:b], c)
            k = torch.arange(len(i), device=DEV) - torch.repeat_interleave(c.cumsum(0) - c, c)
            x, y = lo[i, 0] + k % n[i, 0], lo[i, 1] + k // n[i, 0]
            yield i, x, y, y * self.w + x

    def triangles(self, tri):
        """Yields (triangle, pixel, weights of the corners, 1 / distance) for every covered pixel. tri: [T, 3, 3]."""
        v = self.project(tri)
        xy, inv = v[..., :2], v[..., 2]
        e1, e2 = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
        area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        ok = (inv > 0).all(1) & (area.abs() > 1e-6)
        for i, x, y, pix in self.boxes(xy.amin(1) - 0.5, xy.amax(1) - 0.5, ok):
            px, py = x + 0.5 - xy[i, 0, 0], y + 0.5 - xy[i, 0, 1]
            b = (px * e2[i, 1] - py * e2[i, 0]) / area[i]
            c = (e1[i, 0] * py - e1[i, 1] * px) / area[i]
            hit = (b >= 0) & (c >= 0) & (b + c <= 1)
            i, pix, b, c = i[hit], pix[hit], b[hit], c[hit]
            bary = torch.stack((1 - b - c, b, c), -1) * inv[i]
            w = bary.sum(-1)
            yield i, pix, bary / w[:, None], w

    def solid(self, tri, shade):
        for i, pix, bary, w in self.triangles(tri):
            self.depth.scatter_reduce_(0, pix, w, "amax")
            top = w >= self.depth[pix]
            i, pix, bary, w = i[top], pix[top], bary[top], w[top]
            pos = self.eye + self.ray[pix] / w[:, None]
            self.color[pix] = self.fog(shade(i, bary, pos), pos, pix)

    def glass(self, tri, shade):
        for i, pix, bary, w in self.triangles(tri):
            top = w >= self.depth[pix] * 0.999
            i, pix, bary, w = i[top], pix[top], bary[top], w[top]
            pos = self.eye + self.ray[pix] / w[:, None]
            self.color.index_add_(0, pix, shade(i, bary, pos, 1 / (w * self.f)) * self.haze(pos))

    def glow(self, pos, radius, color):
        """Soft light spots. radius [S] in uu, color [S, 3]."""
        v = self.project(pos)
        true = radius * v[:, 2] * self.f
        r = true.clamp(1.2, 500)
        color = color * ((true / r).clamp_max(1) ** 2)[:, None] * self.haze(pos)
        for i, x, y, pix in self.boxes(v[:, :2] - r[:, None], v[:, :2] + r[:, None], v[:, 2] > 0):
            d2 = ((x + 0.5 - v[i, 0]) ** 2 + (y + 0.5 - v[i, 1]) ** 2) / r[i] ** 2
            a = (1 - d2).clamp_min(0) ** 2 * (v[i, 2] > self.depth[pix] * 0.985)
            self.color.index_add_(0, pix, color[i] * a[:, None])

    def haze(self, pos):
        return torch.exp(-((pos - self.eye).norm(dim=-1, keepdim=True) / self.view) ** 2)

    def fog(self, color, pos, pix):
        return self.back[pix] + (color - self.back[pix]) * self.haze(pos)

    def image(self, ss):
        """Glow around bright spots, tone mapping and downsampling."""
        c = F.avg_pool2d(self.color.view(1, self.h, self.w, 3).permute(0, 3, 1, 2).clamp_max(6), ss)
        x, bloom = F.avg_pool2d((c - 0.55).clamp_min(0), 2), 0
        for weight in (0.26, 0.15, 0.09):
            k = torch.exp(-torch.linspace(-2, 2, 13, device=DEV) ** 2)
            k = (k / k.sum()).view(1, 1, 1, -1).expand(3, 1, 1, -1)
            x = F.conv2d(F.pad(x, (6, 6, 6, 6), "replicate"), k, groups=3)
            x = F.conv2d(x, k.transpose(2, 3), groups=3)
            bloom = bloom + weight * F.interpolate(x, c.shape[-2:], mode="bilinear", align_corners=False)
            x = F.avg_pool2d(x, 2, ceil_mode=True)
        c = (c + bloom)[0].permute(1, 2, 0)
        h, w = c.shape[:2]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=DEV), torch.linspace(-1, 1, w, device=DEV), indexing="ij")
        c = c * (1 - 0.28 * (xx * xx + yy * yy) / 2)[..., None]
        c = 1 - torch.exp(-1.55 * c)
        gray = (c @ vec(0.25, 0.65, 0.10))[..., None]
        c = (gray + (c - gray) * 1.22 - 0.004).clamp(0, 1)
        c = c * (0.80 + 0.20 * smooth(c, 0.0, 0.5))          # a little more contrast
        return (c.clamp(0, 1) ** (1 / 2.2) * 255 + 0.5).byte().cpu().numpy()


# ------------------------------------------------------------------------------------------------------------- models
def fan(points):
    return [(points[0], points[i], points[i + 1]) for i in range(1, len(points) - 1)]


def loft(rings, caps=True):
    """Triangles between consecutive rings of equally many points, plus both ends."""
    t = []
    for a, b in zip(rings, rings[1:]):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            t += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
    return t + (fan(rings[0]) + fan(rings[-1]) if caps else [])


def box(x0, x1, y0, y1, z0, z1):
    return loft([[(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)] for x in (x0, x1)])


def car_model():
    """A generic buggy. Returns triangles [K, 3, 3] and per triangle the part: 0 paint, 1 glass, 2 rubber, 3 trim, 4 light."""
    parts = []

    def side(profile, ys, part):                            # side view (x, z), repeated at several y with a scale
        cx, cz = (sum(p[k] for p in profile) / len(profile) for k in (0, 1))
        parts.append((loft([[(cx + (x - cx) * s, y, cz + (z - cz) * s) for x, z in profile] for y, s in ys]), part))

    side([(-50, 8), (-56, 20), (-53, 37), (-20, 38), (22, 35), (60, 23), (68, 14), (64, 6)],
         [(-33, 0.82), (-27, 1), (27, 1), (33, 0.82)], 0)
    side([(-44, 36), (-30, 55), (2, 56), (30, 34)], [(-25, 0.72), (-19, 1), (19, 1), (25, 0.72)], 1)
    side([(-32, 54.5), (-29, 58.5), (1, 58.5), (5, 54.5)], [(-19, 0.9), (19, 0.9)], 0)
    parts.append((box(-64, -48, -36, 36, 54, 58), 0))       # wing
    for y in (-26, 26):
        parts.append((box(-59, -51, y - 2, y + 2, 34, 55), 3))
        parts.append((box(60, 67.5, y - 7, y + 7, 15, 20), 4))
    parts.append((box(-60, -52, -20, 20, 22, 27), 5))
    parts.append((box(56, 72, -30, 30, 5, 9), 3))
    for x, r in ((-34, 18), (46, 16)):
        for y in (-38, 38):
            ring = [(math.cos(k * math.pi / 8), math.sin(k * math.pi / 8)) for k in range(16)]
            parts.append((loft([[(x + r * q * c, y + dy, r + r * q * s) for c, s in ring]
                                for dy, q in ((-9, 0.85), (-6, 1), (6, 1), (9, 0.85))]), 2))
            for dy in (-9.6, 9.6):
                parts.append((fan([(x + r * 0.55 * c, y + dy, r + r * 0.55 * s) for c, s in ring]), 3))
    tri = [t for p, _ in parts for t in p]
    kind = [k for p, k in parts for _ in p]
    return torch.tensor(tri, dtype=torch.float32, device=DEV) - vec(0, 0, 17), torch.tensor(kind, device=DEV)


def ball_model(n=20):
    p = [[(math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), math.cos(a)) for b in (2 * math.pi * j / (2 * n) for j in range(2 * n))]
         for a in (math.pi * i / n for i in range(n + 1))]
    return torch.tensor(loft(p, caps=False), dtype=torch.float32, device=DEV)


def arena_model():
    """Glass walls with rounded corners and ramps: triangles [K, 3, 3] and the position along the wall [K, 3]."""
    ring = [(HX, HY - CORNER), (HX - CORNER, HY), (-HX + CORNER, HY), (-HX, HY - CORNER),
            (-HX, -HY + CORNER), (-HX + CORNER, -HY), (HX - CORNER, -HY), (HX, -HY + CORNER)]
    pts, n = [], len(ring)
    for i in range(n):
        p, q, r = (torch.tensor(ring[(i + k) % n], dtype=torch.float64) for k in (-1, 0, 1))
        a, b = q + (p - q) / (p - q).norm() * 420, q + (r - q) / (r - q).norm() * 420
        for t in (0, 0.25, 0.5, 0.75, 1):                   # rounded corner
            pts.append((1 - t) ** 2 * a + 2 * t * (1 - t) * q + t * t * b)
        nxt = r + (q - r) / (q - r).norm() * 420
        m = max(1, round(float((nxt - b).norm()) / 900))
        pts += [b + (nxt - b) * k / m for k in range(1, m)]
    pts = torch.stack(pts)
    along = torch.cat((torch.zeros(1), (pts.roll(-1, 0) - pts).norm(dim=1).cumsum(0).float()))
    tang = pts.roll(-1, 0) - pts.roll(1, 0)
    inward = torch.stack((-tang[:, 1], tang[:, 0]), 1) / tang.norm(dim=1, keepdim=True)
    profile = [(260, 0), (130, 35), (35, 130), (0, 260), (0, 700), (0, 1300), (0, 2044)]
    rings = [torch.cat((pts + inward * d, torch.full((len(pts), 1), float(z))), 1).tolist() for d, z in profile]
    tri, s, m = [], [], len(pts)
    for a, b in zip(rings, rings[1:]):
        for i in range(m):
            j = (i + 1) % m
            tri += [(a[i], a[j], b[j]), (a[i], b[j], b[i])]
            s += [(along[i], along[i + 1], along[i + 1]), (along[i], along[i + 1], along[i])]
    return torch.tensor(tri, dtype=torch.float32, device=DEV), torch.tensor(s, dtype=torch.float32, device=DEV)


def goal_models():
    """Nets as glass, posts as solid parts. Both goals, with the team as sign of y."""
    net, posts = [], []
    X, Z, Y, B = GOAL_X, GOAL_Z, HY, GOAL_Y
    for s in (-1, 1):
        for q in ([(-X, s * B, 0), (X, s * B, 0), (X, s * B, Z), (-X, s * B, Z)],
                  [(-X, s * Y, 0), (-X, s * B, 0), (-X, s * B, Z), (-X, s * Y, Z)],
                  [(X, s * Y, 0), (X, s * B, 0), (X, s * B, Z), (X, s * Y, Z)],
                  [(-X, s * Y, Z), (X, s * Y, Z), (X, s * B, Z), (-X, s * B, Z)]):
            net += fan(q)
        w = 26
        posts += box(-X - w, -X + w, s * Y - w, s * Y + w, 0, Z + w) + box(X - w, X + w, s * Y - w, s * Y + w, 0, Z + w)
        posts += box(-X, X, s * Y - w, s * Y + w, Z - w, Z + w)
    return (torch.tensor(t, dtype=torch.float32, device=DEV) for t in (net, posts))


# -------------------------------------------------------------------------------------------------------------- scene
def line(d, half, fp):
    """Coverage of a line of half width `half` at distance d, for pixels of size fp."""
    return ((half - d.abs()) / fp + 0.5).clamp(0, 1) * (2 * half / fp).clamp(0, 1)


def grid_line(x, step, half, fp):
    return line((x / step - (x / step).round()) * step, half, fp)


def octagon(x, y):
    """Distance to the field border, negative inside."""
    x, y = x.abs(), y.abs()
    return torch.maximum(torch.maximum(x - HX, y - HY), (x + y - (HX + HY - CORNER)) / math.sqrt(2))


class Scene:
    def __init__(self, data, args):
        self.d, self.args = data, args
        self.n, self.cars = data["ball"].shape[1], data["car"].shape[2]
        col, row = torch.arange(self.n, device=DEV) % args.cols, torch.arange(self.n, device=DEV) // args.cols
        self.origin = torch.stack((row * CELL_X, col * CELL_Y, torch.zeros_like(row)), -1).float()
        self.car_tri, self.car_part = car_model()
        self.ball_tri = ball_model()
        self.wall_tri, self.wall_s = arena_model()
        self.net_tri, self.post_tri = goal_models()
        self.pads = PAD_POSITIONS.to(DEV).float()
        g = (1 + math.sqrt(5)) / 2
        ico = [(0, a, b * g) for a in (-1, 1) for b in (-1, 1)]
        self.ico = unit(torch.tensor([p[k:] + p[:k] for p in ico for k in range(3)], dtype=torch.float32, device=DEV))
        self.team = torch.stack([BLUE] * (self.cars // 2) + [ORANGE] * (self.cars // 2))
        self.sparks = unit(torch.randn(170, 3, device=DEV)) * torch.rand(170, 1, device=DEV) ** 0.5
        self.spin = torch.eye(3, device=DEV).repeat(self.n, 1, 1)
        self.goals = [(int(f), int(i)) for f, i in data["goal"].nonzero().tolist()]
        self.hero, self.goal_frame = self.pick_hero()
        self.side = 1 if float(self.d["ball"][self.goal_frame - 1, self.hero, 1]) > 0 else -1
        self.track = self.camera_track()

    def pick_hero(self):
        """The match with the best goal in the first part of the clip, away from the edge of the grid: fast and high."""
        a, T = self.args, len(self.d["ball"])
        best = (-1, self.n // 2 + a.cols // 2, T // 3)
        for f, i in self.goals:
            if 0.24 * T < f < 0.42 * T and a.rows * 0.25 < i // a.cols < a.rows * 0.65 and a.cols * 0.25 < i % a.cols < a.cols * 0.75:
                early = [g for g, j in self.goals if j == i and g < f]
                if early:
                    continue
                w = slice(max(0, f - 2 * FPS), f)
                gap = (self.d["car"][w, i] - self.d["ball"][w, i, None]).norm(dim=-1)
                aerial = torch.where(gap < 260, self.d["car"][w, i, :, 2], 0.0).amax()
                best = max(best, (float(self.d["vel"][f - 1, i].norm() + 2 * aerial), i, f))
        print(f"close-up: match {best[1]}, goal at frame {best[2]}" + ("" if best[0] >= 0 else " (none found, try another --seed)"))
        return best[1], best[2]

    def camera_track(self):
        """Point to look at in the hero match, smoothed over time; stays at the goal after it was scored."""
        p = 0.8 * self.d["ball"][:, self.hero] + 0.2 * self.d["car"][:, self.hero].mean(1)
        p[self.goal_frame:] = p[self.goal_frame - 1].clone()
        t = torch.arange(len(p), device=DEV).float()
        w = torch.exp(-((t[:, None] - t[None]) / 11) ** 2)
        return (w / w.sum(1, keepdim=True)) @ p

    def camera(self, f):
        T, a = len(self.track), self.args
        u = smooth(f, self.goal_frame + 4, T * 0.90)
        dist = 2250 * (a.height_uu / 2250) ** u
        k = smooth(u, 0.0, 0.6)
        look = self.track[f] * vec(0.9, 1, 0.5) + vec(0, 0, 190)
        look = look * (1 - k) + self.origin[self.hero] * 1.0 + vec(0, 0, 0) * k
        pitch = math.radians(17 + 17 * smooth(u, 0.0, 0.8))
        yaw = self.side * math.radians(-38 + 14 * f / T + 34 * u)      # from the midfield towards the goal
        eye = look + dist * vec(math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
        return eye, look, u

    def side_color(self, y):
        """Blue half, orange half, pale in between."""
        t = smooth(y, -HY, HY)[:, None]
        return BLUE * (1 - t) + ORANGE * t + 0.35 * (1 - (2 * t - 1).abs()) * vec(0.8, 0.9, 1.0)

    def draw(self, f):
        a, d, ss = self.args, self.d, self.args.supersample
        eye, look, u = self.camera(f)
        cv = Canvas(a.width * ss, a.height * ss, eye, look, 58)
        cv.view = 26_000 + 104_000 * u
        grow = 1.25 + 1.6 * u                               # keeps cars and ball visible from far away
        flash = torch.zeros(self.n, 3, device=DEV)
        for g, i in self.goals:
            if 0 <= f - g < 48:
                flash[i] += (BLUE if int(d["goal"][g, i]) == 1 else ORANGE) * (1 - (f - g) / 48) ** 2
        ball = d["ball"][f] + self.origin
        ball[:, 2] += 92 * (grow - 1)
        car = d["car"][f] + self.origin[:, None]
        fwd, up = d["fwd"][f], d["up"][f]
        car = car + up * 17 * (grow - 1)
        axes = torch.stack((fwd, torch.linalg.cross(up, fwd), up), -2)         # [N, C, 3, 3]: rows are the car's axes
        cars = ((self.car_tri * grow) @ axes[:, :, None] + car[:, :, None, None]).flatten(0, 1)     # [N*C, K, 3, 3]
        alive = ~d["demo"][f].flatten()
        ids = alive.nonzero()[:, 0]
        cars = cars[ids]
        balls = self.ball_tri * 92 * grow + ball[:, None, None]

        self.floor(cv, f, flash, torch.cat((cars.flatten(0, 1), balls.flatten(0, 1))))
        self.solids(cv, cars, ids, balls, f)

        # Walls and nets
        near = (self.origin - eye).norm(dim=1) < 2.6 * cv.view
        org = self.origin[near]

        def wall(i, bary, pos, fp):
            k = i // len(self.wall_tri)
            s = (self.wall_s[i % len(self.wall_tri)] * bary).sum(-1)
            q = pos - org[k]
            z = q[:, 2]
            open_ = (q[:, 0].abs() < GOAL_X) & (z < GOAL_Z) & (q[:, 1].abs() > HY - 300)
            lines = 0.5 * grid_line(s, 640, 7, fp) + 0.5 * grid_line(z - 2044, 511, 7, fp)
            top = line(z - 2044 + (0.5 * fp).clamp_min(22), 22, fp)       # inside the wall also if it is thinner than a pixel
            foot = line(z - 20, 26, fp)
            c = 0.008 + 0.03 * torch.exp(-z / 350) + 0.11 * lines + 1.5 * top + 0.8 * foot
            c = c * smooth((pos - eye).norm(dim=-1), 700, 2600) * ~open_
            return self.side_color(q[:, 1]) * c[:, None] + flash[near][k] * (0.10 + 0.5 * lines)[:, None]

        def net(i, bary, pos, fp):
            k = i // len(self.net_tri)
            q = pos - org[k]
            m = torch.maximum(torch.maximum(grid_line(q[:, 0], 110, 5, fp) * (q[:, 0].abs() < GOAL_X - 5), grid_line(q[:, 2] - 20, 110, 5, fp)),
                              grid_line(q[:, 1], 110, 5, fp) * (q[:, 1].abs() < GOAL_Y - 5))
            return torch.where(q[:, 1:2] < 0, BLUE, ORANGE) * (0.10 + 0.45 * m)[:, None] + 0.25 * flash[near][k]

        cv.glass((self.wall_tri + org[:, None, None]).flatten(0, 1), wall)
        cv.glass((self.net_tri + org[:, None, None]).flatten(0, 1), net)
        self.lights(cv, f, u, grow, ball)
        cv.color *= 1 + 0.45 * u
        im = Image.fromarray(cv.image(ss))
        fade = smooth(f, 0.86 * len(self.track), 0.95 * len(self.track))
        return self.caption(im, f"{self.n} matches, one GPU", fade) if fade > 0 and not a.no_text else im

    def floor(self, cv, f, flash, casters):
        a, d = self.args, self.d
        t = -cv.eye[2] / cv.ray[:, 2]
        hit = (cv.ray[:, 2] < -1e-5) & (t > 0) & (t < 3 * cv.view)
        cv.back = SKY + vec(0.010, 0.022, 0.060) * torch.exp(-(cv.ray[:, 2:] / cv.ray.norm(dim=1, keepdim=True)).abs() * 9)
        cv.color = cv.back.clone()
        pix = hit.nonzero()[:, 0]
        t = t[pix]
        pos = cv.eye + cv.ray[pix] * t[:, None]
        cv.depth[pix] = 1 / t
        fp = t / cv.f / (cv.ray[pix, 2].abs() / cv.ray[pix].norm(dim=1)).clamp_min(0.05).sqrt()
        row, col = (pos[:, 0] / CELL_X).round(), (pos[:, 1] / CELL_Y).round()
        valid = (row >= 0) & (row < a.rows) & (col >= 0) & (col < a.cols)
        k = (row.clamp(0, a.rows - 1) * a.cols + col.clamp(0, a.cols - 1)).long()
        x, y = pos[:, 0] - row * CELL_X, pos[:, 1] - col * CELL_Y
        border = octagon(x, y)
        inside = valid & (border < 0)
        in_goal = valid & (x.abs() < GOAL_X) & (y.abs() < GOAL_Y) & ~inside
        # Outside: dark ground with a faint grid
        c = vec(0.006, 0.008, 0.016) + vec(0.02, 0.035, 0.07) * (0.35 * torch.maximum(grid_line(pos[:, 0], 1350, 8, fp), grid_line(pos[:, 1], 1460, 8, fp)))[:, None]
        side = self.side_color(y)
        c = c + side * (0.05 * torch.exp(-border.clamp_min(0) / 380) * valid)[:, None]
        # Pitch: mown stripes, light in the middle, tinted towards the goals
        detail = (320 / fp).clamp(0, 1)
        stripes = 1 + 0.20 * detail * torch.sign(torch.sin(y * math.pi / 640)) + 0.05 * detail * torch.sign(torch.sin(x * math.pi / 512))
        grass = vec(0.012, 0.092, 0.044) * (stripes * (0.75 + 0.5 * torch.exp(-(x * x + y * y) / 3500 ** 2)))[:, None]
        grass = grass + side * (0.012 + 0.050 * smooth(y.abs(), 2200, HY))[:, None]
        r = torch.hypot(x, y)
        marks = torch.stack((line(y, 16, fp), line(r - 915, 16, fp), line(border + 270, 14, fp),
                             line(torch.maximum(x.abs() - 1500, 3900 - y.abs()), 14, fp) * (y.abs() < HY - 270)), 0).amax(0)
        grass = grass + vec(0.42, 0.50, 0.58) * marks[:, None]
        shade = torch.zeros(len(cv.depth), device=DEV)
        flat = casters - SUN * (casters[..., 2:] / SUN[2])
        for _, p, _, _ in cv.triangles(flat):
            shade[p] = 1.0
        grass = grass * (1 - 0.72 * shade[pix])[:, None]
        # Boost pads
        for lo in range(0, len(pix), 400_000):
            q = slice(lo, lo + 400_000)
            dist = torch.hypot(x[q, None] - self.pads[:, 0], y[q, None] - self.pads[:, 1])
            on = d["pads"][f][k[q]]
            size = torch.where(self.pads[:, 2] > 72, 170.0, 75.0)
            ring = line(dist - size, 13, fp[q, None]) * (0.18 + 0.9 * on)
            light = on * torch.exp(-(dist / size) ** 2) * 0.55
            grass[q] += vec(1.0, 0.55, 0.08) * (ring + light).sum(1, keepdim=True)
        # Marker below the ball, as in the game
        b = d["ball"][f][k]
        ring = line(torch.hypot(x - b[:, 0], y - b[:, 1]) - 135, 9, fp) * smooth(b[:, 2], 130, 400)
        grass = grass + 0.7 * ring[:, None] + flash[k] * (0.05 + 0.14 * torch.exp(-r / 4000))[:, None]
        goal_floor = torch.where(y[:, None] < 0, BLUE, ORANGE) * 0.09
        c = torch.where(inside[:, None], grass, torch.where(in_goal[:, None], goal_floor, c))
        cv.color[pix] = cv.fog(c, pos, pix)

    def solids(self, cv, cars, ids, balls, f):
        def light(base, n, pos, gloss, rim=0.25):
            view = unit(cv.eye - pos)
            n = torch.where((n * view).sum(-1, keepdim=True) < 0, -n, n)
            sun = (n @ SUN).clamp_min(0)[:, None]
            half = (n * unit(view + SUN)).sum(-1, keepdim=True).clamp_min(0)
            edge = (1 - (n * view).sum(-1, keepdim=True).clamp(0, 1)) ** 3
            sky = 0.5 + 0.5 * n[:, 2:]
            return base * (0.95 * sun + 0.40 * sky + 0.10) + gloss * (half ** 60 * 1.4 + 0.25 * half ** 12) + rim * edge * vec(0.5, 0.65, 0.9)

        K, tri = len(self.car_part), cars.flatten(0, 1)
        normal = unit(torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        paint = self.team[ids % self.cars]

        def car(i, bary, pos):
            part, body = self.car_part[i % K], paint[i // K]
            table = torch.tensor([[0, 0, 0], [.012, .016, .024], [.014, .014, .016], [.16, .17, .19], [0, 0, 0], [0, 0, 0]], device=DEV)
            base = table[part] + body * (part == 0)[:, None] * 1.05
            c = light(base, normal[i], pos, (vec(.55, .8, .06, .5, 0, 0)[part])[:, None])
            return c + (part == 4)[:, None] * vec(1.6, 1.8, 2.0) + (part == 5)[:, None] * (body * 1.6 + 0.1)

        cv.solid(tri, car)
        B, tri = len(self.ball_tri), balls.flatten(0, 1)

        def ball(i, bary, pos):
            n = unit((self.ball_tri[i % B] * bary[..., None]).sum(1))
            local = (self.spin[i // B] @ n[..., None])[..., 0]
            top = (local @ self.ico.T).topk(2, dim=1)[0]
            seam = smooth(0.055 - (top[:, 0] - top[:, 1]), 0.0, 0.03)
            spot = smooth(top[:, 0], 0.945, 0.955)
            base = vec(0.62, 0.64, 0.68) * (1 - 0.72 * torch.maximum(seam, spot))[:, None]
            return light(base, n, pos, 0.35, 0.5) + 0.05

        cv.solid(tri, ball)
        posts = (self.post_tri + self.origin[:, None, None]).flatten(0, 1)
        half = len(self.post_tri) // 2
        cv.solid(posts, lambda i, bary, pos: torch.where((i % (2 * half) < half)[:, None], BLUE, ORANGE) * 1.5 + 0.12)

    def lights(self, cv, f, u, grow, ball):
        d = self.d
        pos, rad, col = [ball], [torch.full((self.n,), 170 * grow, device=DEV)], [(vec(0.05, 0.06, 0.08) * (1 + 2 * u)).expand(self.n, 3)]
        big = self.pads[self.pads[:, 2] > 72]
        i, j = (d["pads"][f][:, :6] > 0.5).nonzero().T
        orb = self.origin[i] + big[j] * vec(1, 1, 0) + vec(0, 0, 150)
        for r, c in ((95, vec(2.2, 1.3, 0.25)), (260, vec(0.35, 0.16, 0.02))):
            pos.append(orb), rad.append(torch.full((len(i),), float(r), device=DEV)), col.append(c.expand(len(i), 3))
        # Boost: a trail of glowing spots along the path of the last frames
        for age in range(0, 11):
            g = f - age
            if g < 1:
                break
            tail = lambda h: d["car"][h] - d["fwd"][h] * 62 * grow + d["up"][h] * (6 + 17 * (grow - 1))  # noqa: E731
            p, q = tail(g), tail(g - 1)
            on = d["boost"][g] & ((p - q).norm(dim=-1) < 200) & ~d["demo"][f]
            i, j = on.nonzero().T
            for part in (0.0, 0.33, 0.67):
                h = (age + part) / 11
                x = p[i, j] + (q[i, j] - p[i, j]) * part + self.origin[i]
                x = x + torch.randn_like(x) * 9 * h * grow
                heat = vec(1.9, 1.35, 0.7) * (1 - h) ** 3 + self.team[j] * 0.75 * (1 - h) ** 1.5
                pos.append(x), rad.append(torch.full((len(i),), (24 + 34 * h) * grow, device=DEV)), col.append(heat)
        # Goals: sparks and a bright flash
        for g, i in self.goals:
            t = (f - g) / FPS
            if 0 <= t < 1.6:
                c = BLUE if int(d["goal"][g, i]) == 1 else ORANGE
                at = d["ball"][max(g - 1, 0), i] + self.origin[i]
                n = len(self.sparks)
                for tail in range(8 if i == self.hero else 2):              # each spark drags a fading tail
                    s = max(0.0, t - 0.014 * tail)
                    p = at + self.sparks * 2600 * (1 - math.exp(-2.4 * s)) * vec(1, 0.8, 0.8) - vec(0, 0, 700 * s * s)
                    p[:, 2] = p[:, 2].abs()
                    k = (1 - t / 1.6) ** 1.3 * min(1.0, 0.12 + 1.6 * t) * 0.72 ** tail
                    pos.append(p), rad.append(torch.full((n,), (24 - 2 * tail) * (0.2 + 0.8 * grow), device=DEV))
                    col.append((c * 2.4 + (0.9 if tail < 2 else 0.1)) * k * torch.ones(n, 1, device=DEV))
                pos.append(at[None]), rad.append(vec(900 + 2200 * t)), col.append((c * 0.9 + 0.12)[None] * max(0.0, 1 - t / 0.8) ** 2)
        cv.glow(torch.cat(pos), torch.cat(rad), torch.cat(col))

    def turn_ball(self, f):
        """Keeps track of how far every ball has turned, for its pattern."""
        w = self.d["ang"][f] * TICKS / 120
        x, y, z = w.T
        o = torch.zeros_like(x)
        m = torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).view(-1, 3, 3)
        self.spin = self.spin @ torch.linalg.matrix_exp(m).transpose(1, 2)

    @staticmethod
    def caption(im, text, alpha):
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        w, h = im.size
        ImageDraw.Draw(layer).text((w * 0.035, h * 0.935), text, font=ImageFont.load_default(h * 0.05), anchor="ls",
                                   fill=(255, 255, 255, int(235 * alpha)))
        return Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")


def save(images, path, quality):
    kind = os.path.splitext(path)[1].lower()
    wait = [round(1000 / FPS)] * (len(images) - 1) + [1400]
    if kind == ".webp":
        images[0].save(path, save_all=True, append_images=images[1:], duration=wait, loop=0, quality=quality, method=4)
    elif kind == ".gif":
        images[0].save(path, save_all=True, append_images=images[1:], duration=wait, loop=0)
    else:
        os.makedirs(path, exist_ok=True)
        for i, im in enumerate(images):
            im.save(os.path.join(path, f"{i:04d}.png"))
        return
    print(f"{path}: {len(images)} frames, {os.path.getsize(path) / 1e6:.1f} MB")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meshes", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="wall.webp")
    ap.add_argument("--team", type=int, default=2, help="team size")
    ap.add_argument("--cols", type=int, default=24)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--frames", type=int, default=300, help=f"{FPS} frames = 1 second")
    ap.add_argument("--only", default="", help="draw only these frames, e.g. 0,60,120")
    ap.add_argument("--warmup", type=float, default=20.0, help="seconds of play before the recording")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--supersample", type=int, default=2)
    ap.add_argument("--height-uu", type=float, default=74_000, help="distance of the camera at the end")
    ap.add_argument("--quality", type=int, default=72, help="of the .webp file")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    scene = Scene(simulate(args), args)
    only = [int(x) for x in args.only.split(",")] if args.only else range(args.frames)
    images = []
    for f in range(args.frames):
        scene.turn_ball(f)
        if f in only:
            images.append(scene.draw(f))
    save(images, args.out, args.quality)


if __name__ == "__main__":
    main()
