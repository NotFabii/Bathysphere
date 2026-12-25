"""Starts a training script once per GPU. Does the job of torchrun, which does not run on Windows.

    python -m bathysphere.launch --gpus 2 examples/train.py --meshes ...

Several machines: run it on each, with the address of machine 0 and its own number.

    python -m bathysphere.launch --gpus 1 --nodes 2 --node 0 --master 192.168.1.10 examples/train.py --meshes ...
"""
import argparse
import os
import subprocess
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", type=int, required=True, help="processes on this machine, the same number on every machine")
    ap.add_argument("--nodes", type=int, default=1, help="number of machines")
    ap.add_argument("--node", type=int, default=0, help="number of this machine, starting at 0")
    ap.add_argument("--master", default="127.0.0.1", help="address of machine 0")
    ap.add_argument("--port", type=int, default=29500, help="free port on machine 0")
    ap.add_argument("script")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()

    procs = []
    try:
        for i in range(a.gpus):
            env = dict(os.environ, MASTER_ADDR=a.master, MASTER_PORT=str(a.port), WORLD_SIZE=str(a.nodes * a.gpus),
                       RANK=str(a.node * a.gpus + i), LOCAL_RANK=str(i))
            procs.append(subprocess.Popen([sys.executable, a.script, *a.args], env=env))
        while True:
            codes = [p.poll() for p in procs]
            if any(codes):                          # one failed: the others would wait for it forever
                return next(c for c in codes if c)
            if all(c == 0 for c in codes):
                return 0
            time.sleep(0.2)
    except KeyboardInterrupt:
        return 130
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    sys.exit(main())
