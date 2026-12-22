"""Renders a checkpoint from examples/train.py as a GIF: starts on one match and zooms out to a whole wall of them.

    python examples/render.py --meshes path/to/collision_meshes --ckpt runs/default/ckpt_final.pt --out wall.gif

Needs Pillow (pip install pillow). All matches are simulated in one batch on the GPU; only the drawing uses the CPU.
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from bathysphere import Env, PPOConfig  # noqa: E402
from bathysphere.ppo import ActorCritic  # noqa: E402
from bathysphere.sim import PAD_POSITIONS  # noqa: E402

BG, FIELD, LINE = (11, 14, 20), (22, 28, 38), (62, 74, 92)
BLUE, ORANGE, BALL, BOOST, PAD = (64, 150, 255), (255, 145, 48), (245, 247, 250), (255, 214, 92), (120, 104, 52)
HX, HY, CORNER, GOAL_X, GOAL_D = 4096.0, 5120.0, 1152.0, 893.0, 880.0
CELL_W, CELL_H = 2 * (HY + GOAL_D) + 900, 2 * HX + 900      # one match incl. margin; the long side is horizontal
FLASH_FRAMES = 9


@torch.no_grad()
def simulate(args):
    """Returns per frame: ball [N, 3], cars [N, C, 3], forward [N, C, 2], demoed, boosting, pads, goal."""
    ck = torch.load(args.ckpt, map_location="cuda")
    env = Env(args.meshes, args.cols * args.rows, team_size=args.team, seed=args.seed)
    net = ActorCritic(env.obs_size, env.actions.n, tuple(ck["cfg"].get("hidden", PPOConfig.hidden))).cuda()
    net.load_state_dict(ck["net"])
    torch.manual_seed(args.seed)
    obs, frames = env.reset(), []
    for t in range(int(args.warmup * 15) + args.frames):
        a, _ = net.act(obs)
        obs, _, _, _, goal = env.step(a)
        if t >= int(args.warmup * 15):
            s = env.sim.view()
            boosting = (env.prev_action[..., 6] > 0.5) & (s.boost > 0)
            frames.append([x.cpu().numpy() for x in (s.ball_pos, s.car_pos, s.car_forward[..., :2], s.is_demoed, boosting,
                                                     s.pads, goal)])
    return frames


def mix(a, b, w):
    return tuple(int(x + (y - x) * w) for x, y in zip(a, b))


def make_palette() -> Image.Image:
    """Fixed palette: all colors used, plus the blends that antialiasing and the goal flash produce."""
    cols = [BG, FIELD, LINE, mix(BG, LINE, 0.5), mix(FIELD, LINE, 0.5), PAD, mix(FIELD, PAD, 0.5)]
    for c in (BLUE, ORANGE, BALL, BOOST):
        cols += [mix(FIELD, c, w) for w in (0.25, 0.45, 0.65, 0.85, 1.0)]
    for c in (BLUE, ORANGE):
        cols += [mix(FIELD, c, 0.5 * i / FLASH_FRAMES) for i in range(1, FLASH_FRAMES + 1)] + [mix((0, 0, 0), c, 1 / 3)]
    im = Image.new("P", (1, 1))
    im.putpalette([v for c in cols for v in c])
    return im


def pick_hero(frames, args) -> int:
    """A match near the middle that scores during the close-up; otherwise the middle one."""
    best, best_d = (args.rows // 2) * args.cols + args.cols // 2, 1e9
    for f in range(int(len(frames) * 0.12), int(len(frames) * 0.22)):
        for i, g in enumerate(frames[f][6]):
            d = abs(i % args.cols - args.cols // 2) + abs(i // args.cols - args.rows // 2)
            if g and d < best_d:
                best, best_d = i, d
    return best


def draw(frames, args):
    W, H, SS = args.width, args.height, 2
    N, out = args.cols * args.rows, []
    pads = PAD_POSITIONS.tolist()
    flash = [(0, 0)] * N
    hero = pick_hero(frames, args)
    hx, hy = (hero % args.cols + 0.5) * CELL_W, (hero // args.cols + 0.5) * CELL_H
    s0 = min(W / CELL_W, H / CELL_H)
    s1 = max(W / (args.cols * CELL_W), H / (args.rows * CELL_H))
    for f, (ball, car, fwd, demo, boosting, pad, goal) in enumerate(frames):
        u = min(1.0, max(0.0, (f / (len(frames) - 1) - 0.25) / 0.55))
        u = u * u * (3 - 2 * u)
        sc = s0 * (s1 / s0) ** u * SS                       # zoom at constant relative speed
        k = (1 / (sc / SS) - 1 / s0) / (1 / s1 - 1 / s0)    # the camera drifts from the hero match to the centre
        cx = hx + (args.cols * CELL_W / 2 - hx) * k
        cy = hy + (args.rows * CELL_H / 2 - hy) * k
        img = Image.new("RGB", (W * SS, H * SS), BG)
        d = ImageDraw.Draw(img)
        for i in range(N):
            if goal[i]:
                flash[i] = (FLASH_FRAMES, int(goal[i]))
            ox = ((i % args.cols + 0.5) * CELL_W - cx) * sc + W * SS / 2
            oy = ((i // args.cols + 0.5) * CELL_H - cy) * sc + H * SS / 2
            if abs(ox - W * SS / 2) > W * SS / 2 + CELL_W * sc / 2 or abs(oy - H * SS / 2) > H * SS / 2 + CELL_H * sc / 2:
                flash[i] = (max(0, flash[i][0] - 1), flash[i][1])
                continue

            def p(x, y):                                    # field y -> screen x, blue attacks to the right
                return ox + y * sc, oy + x * sc

            left, team = flash[i]
            fill = FIELD
            if left:
                c, w = (BLUE if team == 1 else ORANGE), 0.5 * left / FLASH_FRAMES
                fill = mix(FIELD, c, w)
                flash[i] = (left - 1, team)
            lw = max(1, round(28 * sc))
            X, Y, C = HX, HY, CORNER
            d.polygon([p(-X + C, -Y), p(X - C, -Y), p(X, -Y + C), p(X, Y - C), p(X - C, Y), p(-X + C, Y), p(-X, Y - C),
                       p(-X, -Y + C)], fill=fill, outline=LINE, width=lw)
            for sgn, col in ((-1, BLUE), (1, ORANGE)):
                a, b = p(-GOAL_X, sgn * Y), p(GOAL_X, sgn * (Y + GOAL_D))
                d.rectangle([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])],
                            fill=mix((0, 0, 0), col, 1 / 3), outline=col, width=lw)
            if sc > 0.012:
                d.line([p(-X, 0), p(X, 0)], fill=LINE, width=lw)
                r, (mx, my) = 900 * sc, p(0, 0)
                d.ellipse([mx - r, my - r, mx + r, my + r], outline=LINE, width=lw)
                for j, (px, py, _) in enumerate(pads):
                    if pad[i][j] > 0.5:
                        r, (mx, my) = (150 if j < 6 else 60) * sc, p(px, py)
                        d.ellipse([mx - r, my - r, mx + r, my + r], fill=PAD)
            grow = 1.5 + 1.7 * k                             # keep cars and ball visible when zoomed out
            nc = car.shape[1]
            for c in range(nc):
                if demo[i][c] > 0.5:
                    continue
                x, y, z = car[i][c]
                n = math.hypot(*fwd[i][c]) + 1e-6
                fx, fy = fwd[i][c][0] / n, fwd[i][c][1] / n
                g = grow * (1 + z / 3000)                   # higher = closer to the camera
                L, B = 118 * g, 74 * g
                if boosting[i][c]:
                    d.polygon([p(x - fx * L - fy * B * .6, y - fy * L + fx * B * .6),
                               p(x - fx * L + fy * B * .6, y - fy * L - fx * B * .6),
                               p(x - fx * L * 2.4, y - fy * L * 2.4)], fill=BOOST)
                d.polygon([p(x + fx * L + fy * B * .6, y + fy * L - fx * B * .6),
                           p(x + fx * L - fy * B * .6, y + fy * L + fx * B * .6),
                           p(x - fx * L - fy * B, y - fy * L + fx * B), p(x - fx * L + fy * B, y - fy * L - fx * B)],
                          fill=BLUE if c < nc // 2 else ORANGE)
            x, y, z = ball[i]
            r, (mx, my) = 125 * grow * (1 + z / 1800) * sc, p(x, y)
            d.ellipse([mx - r, my - r, mx + r, my + r], fill=BALL)
        out.append(img.resize((W, H), Image.LANCZOS))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="wall.gif")
    ap.add_argument("--team", type=int, default=2, help="team size")
    ap.add_argument("--cols", type=int, default=20)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--frames", type=int, default=135, help="15 frames = 1 second of play")
    ap.add_argument("--warmup", type=float, default=20.0, help="seconds of play before the recording")
    ap.add_argument("--width", type=int, default=840)
    ap.add_argument("--height", type=int, default=472)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    imgs = draw(simulate(args), args)
    pal = make_palette()                                    # one palette for all frames: no flicker, smaller file
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=[70] * (len(q) - 1) + [1200], loop=0, optimize=False)
    print(f"{args.out}: {len(q)} frames, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
