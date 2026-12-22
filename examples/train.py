"""Self-play PPO with the baseline obs/actions/rewards.

    python examples/train.py --meshes path/to/collision_meshes --sims 2048 --modes 1,2,3
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bathysphere import Env, PPO, PPOConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", required=True, help="folder with the dumped Soccar collision meshes (.cmf)")
    ap.add_argument("--sims", type=int, default=2048, help="matches per mode")
    ap.add_argument("--modes", default="1", help="team sizes, e.g. 1 or 1,2,3 (one env per mode, trained together)")
    ap.add_argument("--tick-skip", type=int, default=8)
    ap.add_argument("--batch", type=int, default=100_000)
    ap.add_argument("--minibatch", type=int, default=12_500, help="raise it together with --batch: larger is much faster")
    ap.add_argument("--iterations", type=int, default=1_000_000)
    ap.add_argument("--out", default="runs/default")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    modes = [int(m) for m in args.modes.split(",")]
    envs = [Env(args.meshes, args.sims, team_size=m, tick_skip=args.tick_skip, seed=args.seed + 1000 * m) for m in modes]
    ppo = PPO(envs, PPOConfig(batch_size=args.batch, minibatch_size=args.minibatch))
    if args.resume:
        ppo.load(args.resume)
    os.makedirs(args.out, exist_ok=True)
    print(f"modes {modes}, {sum(e.n_agents for e in envs)} agents, horizon {ppo.horizon}, "
          f"params {sum(p.numel() for p in ppo.net.parameters()):,}")
    t_start = time.time()
    for it in range(args.iterations):
        info = ppo.train_iteration()
        print(f"it {ppo.iteration:6d}  steps {info['steps']:>12,}  sps {info['sps']:>9,.0f}  "
              f"rew {info['reward']:+.4f}  goals {info['goals']:5d}  touches {info['touches']:7.0f}  ent {info['entropy']:.3f}  "
              f"vloss {info['value_loss']:.3f}  clip {info['clip_frac']:.3f}  "
              f"[collect {info['collect_s']:.2f}s update {info['update_s']:.2f}s]", flush=True)
        if ppo.iteration % args.save_every == 0:
            ppo.save(os.path.join(args.out, f"ckpt_{ppo.iteration}.pt"))
    ppo.save(os.path.join(args.out, "ckpt_final.pt"))
    print(f"done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
