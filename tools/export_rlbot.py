"""Turns a checkpoint into a bot for the real game, for RLBot v5 (https://rlbot.org).

    python tools/export_rlbot.py runs/default/ckpt_final.pt --out my_bot --name "My Bot"
    pip install -r my_bot/requirements.txt

Then add the folder in the RLBot launcher. For agents trained with DefaultObs and LookupTableAction.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bathysphere import export_rlbot  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True, help="folder of the bot")
    ap.add_argument("--name", default="Bathysphere", help="name in the game")
    ap.add_argument("--tick-skip", type=int, default=8, help="as in training")
    ap.add_argument("--sample", action="store_true", help="draw actions by their probability, as in training")
    ap.add_argument("--python", default="python", help="python that has numpy and rlbot, used to start the bot")
    args = ap.parse_args()
    export_rlbot(args.checkpoint, args.out, args.name, args.tick_skip, not args.sample, args.python)
    print(f"bot written to {os.path.join(args.out, 'bot.toml')}")


if __name__ == "__main__":
    main()
