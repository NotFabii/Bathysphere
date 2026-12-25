"""Self-play PPO with the baseline obs/actions/rewards.

    python examples/train.py --meshes path/to/collision_meshes --sims 2048 --modes 1,2,3
    torchrun --standalone --nproc_per_node=4 examples/train.py --meshes ...      # 4 GPUs, see README for clusters

--sims, --batch and --minibatch are per GPU.
"""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bathysphere import Env, OpponentPool, PPO, PPOConfig, Starts, TrainLog, find_sims, init_distributed  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", required=True, help="folder with the dumped Soccar collision meshes (.cmf)")
    ap.add_argument("--sims", default="2048", help="matches per mode (and GPU), or 'auto' to measure the fastest number")
    ap.add_argument("--modes", default="1", help="team sizes, e.g. 1 or 1,2,3 (one env per mode, trained together)")
    ap.add_argument("--tick-skip", type=int, default=8)
    ap.add_argument("--batch", type=int, default=100_000)
    ap.add_argument("--minibatch", type=int, default=12_500, help="samples per gradient step")
    ap.add_argument("--iterations", type=int, default=1_000_000)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-touch", type=float, default=0.0, help="end an episode after so many seconds without a touch")
    ap.add_argument("--old-opponents", type=float, default=0.0,
                    help="share of the matches against older versions of the agent, e.g. 0.2")
    ap.add_argument("--starts", default=None,
                    help="start situations and their shares, e.g. air=0.2,wall=0.1,shot=0.1 (rest: kickoffs)")
    ap.add_argument("--tensorboard", action="store_true", help="also log for TensorBoard (pip install tensorboard)")
    args = ap.parse_args()
    if args.sims != "auto" and not args.sims.isdigit():
        ap.error("--sims must be a number or 'auto'")
    try:
        starts = Starts.parse(args.starts) if args.starts else None
    except ValueError as e:
        ap.error(str(e))

    dist = init_distributed()
    torch.manual_seed(args.seed)

    modes = [int(m) for m in args.modes.split(",")]
    cfg = PPOConfig(batch_size=args.batch, minibatch_size=args.minibatch)

    def make_envs(n_sims):
        return [Env(args.meshes, n_sims, team_size=m, tick_skip=args.tick_skip, no_touch_seconds=args.no_touch,
                    seed=args.seed + 1000 * m + 100_003 * dist.rank, starts=starts) for m in modes]

    if args.sims == "auto":
        report = (lambda n, sps: print(f"{n:6d} matches per mode: {sps:>9,.0f} steps/s", flush=True)) if dist.is_main else None
        sims = dist.broadcast_object(find_sims(make_envs, cfg, report=report))
        torch.manual_seed(args.seed)
    else:
        sims = int(args.sims)
    envs = make_envs(sims)
    pool = OpponentPool(args.old_opponents, seed=args.seed) if args.old_opponents > 0 else None
    ppo = PPO(envs, cfg, dist=dist, opponents=pool)
    if args.resume:
        ppo.load(args.resume)
    if dist.is_main:
        log = TrainLog(args.out, ppo.iteration, args.tensorboard)
        print(f"modes {modes} with {sims} matches each, {dist.world_size} GPU(s) with {sum(e.n_agents for e in envs)} agents each, "
              f"horizon {ppo.horizon}, params {sum(p.numel() for p in ppo.net.parameters()):,}")
    t_start = time.time()
    for it in range(args.iterations):
        info = ppo.train_iteration()
        if dist.is_main:
            log.write(ppo.iteration, info)
            old = f"old {info['old_goals_for']}:{info['old_goals_against']}  " if pool else ""
            parts = " ".join(f"{k[13:]} {v:.0%}" for k, v in info.items() if k.startswith("reward_share/"))
            parts = f"[{parts}]  " if parts else ""
            print(f"it {ppo.iteration:6d}  steps {info['steps']:>12,}  sps {info['sps']:>9,.0f}  "
                  f"rew {info['reward']:+.4f}  goals {info['goals']:5d}  touches {info['touches']:7.0f}  "
                  f"ent {info['entropy']:.3f}  vloss {info['value_loss']:.3f}  clip {info['clip_frac']:.3f}  {old}"
                  f"{parts}[collect {info['collect_s']:.2f}s update {info['update_s']:.2f}s]", flush=True)
        if ppo.iteration % args.save_every == 0:
            ppo.save(os.path.join(args.out, f"ckpt_{ppo.iteration}.pt"))
    ppo.save(os.path.join(args.out, "ckpt_final.pt"))
    if dist.is_main:
        log.close()
        print(f"done in {time.time() - t_start:.0f}s")
    dist.close()


if __name__ == "__main__":
    main()
