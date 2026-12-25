"""Lets checkpoints play against each other and rates them. Shows whether training still makes progress.

    python tools/evaluate.py --meshes path/to/collision_meshes runs/default              # up to 8 from a folder
    python tools/evaluate.py --meshes ... --team 2 old.pt new.pt

For checkpoints trained with DefaultObs and LookupTableAction. For your own, use bathysphere.play and bathysphere.elo.
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import torch  # noqa: E402

from bathysphere import Env, elo, play  # noqa: E402
from bathysphere.ppo import ActorCritic  # noqa: E402


def find(paths: list[str], limit: int) -> list[str]:
    files = []
    for p in paths:
        if os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "ckpt_*[0-9].pt")), key=lambda f: int(re.findall(r"\d+", f)[-1]))
            if len(found) > limit:                   # evenly spread, always with the first and the last
                found = [found[round(i * (len(found) - 1) / (limit - 1))] for i in range(limit)]
            files += found
        else:
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="files, or folders with ckpt_<iteration>.pt")
    ap.add_argument("--meshes", required=True)
    ap.add_argument("--team", type=int, default=1, help="team size")
    ap.add_argument("--sims", type=int, default=1024, help="matches per pairing")
    ap.add_argument("--seconds", type=float, default=60.0, help="game time per match")
    ap.add_argument("--limit", type=int, default=8, help="most checkpoints taken from a folder")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.limit < 2:
        ap.error("--limit must be at least 2")
    files = find(args.checkpoints, args.limit)
    if len(files) < 2:
        ap.error("at least two checkpoints are needed")

    torch.manual_seed(args.seed)
    env = Env(args.meshes, args.sims, team_size=args.team, seed=args.seed)
    nets, steps = [], []
    for f in files:
        ck = torch.load(f, map_location="cuda")
        nets.append(ActorCritic(env.obs_size, env.actions.n, tuple(ck["cfg"]["hidden"])).cuda())
        nets[-1].load_state_dict(ck["net"])
        steps.append(ck["steps"])
    goals = [[0] * len(files) for _ in files]
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            goals[i][j], goals[j][i] = play(env, nets[i], nets[j], args.seconds)
            print(f"{os.path.basename(files[i])} {goals[i][j]} : {goals[j][i]} {os.path.basename(files[j])}", flush=True)

    ratings, errors = elo(goals)
    print("\n| Checkpoint | Steps | Goals for : against | Elo |\n|---|---:|---:|---:|")
    for i, f in enumerate(files):
        conceded = sum(row[i] for row in goals)
        print(f"| {os.path.basename(f)} | {steps[i] / 1e6:,.0f}M | {sum(goals[i])} : {conceded} | "
              f"{ratings[i]:+.0f} ± {1.96 * errors[i]:.0f} |")


if __name__ == "__main__":
    main()
