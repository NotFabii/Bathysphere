# Several GPUs and clusters

One process per GPU. Each simulates its own matches and keeps its data. After every minibatch the gradients are averaged
in a single all-reduce, so all processes hold the same network at any time.

## Start

Linux:

```bash
# one machine with 4 GPUs
torchrun --standalone --nproc_per_node=4 examples/train.py --meshes path/to/collision_meshes --sims 4096 --modes 1,2,3 --batch 393216 --minibatch 32768

# two machines with 8 GPUs each: on both, with --node_rank=0 on the first and --node_rank=1 on the second
torchrun --nnodes=2 --node_rank=0 --nproc_per_node=8 --master_addr=<address of the first machine> --master_port=29500 examples/train.py ...
```

`torchrun` does not work on Windows. The included starter does the same there:

```powershell
python -m bathysphere.launch --gpus 4 examples/train.py --meshes path/to/collision_meshes
python -m bathysphere.launch --gpus 1 --nodes 2 --node 0 --master <address of the first machine> examples/train.py ...
```

Every machine needs the code, a library built for its GPU, and the meshes. The machines must reach each other on the
chosen port and on the ports that the processes open between them, so use a private network.

## In your own script

```python
from bathysphere import Env, PPO, PPOConfig, init_distributed

dist = init_distributed()                            # first, before any Env; does nothing in a normal start
env = Env("path/to/collision_meshes", n_sims=512, seed=dist.rank)
ppo = PPO([env], PPOConfig(batch_size=8192, minibatch_size=8192), dist=dist)
info = ppo.train_iteration()                         # numbers over all GPUs
if dist.is_main:
    print(info["sps"])
dist.close()
```

- Give every process another `seed`, otherwise all of them simulate the same matches.
- Call `train_iteration()`, `save()` and `load()` in **every** process. If only one calls them, it waits forever.
- `save()` writes in process 0 only. `load()` reads the file in process 0 and sends it to the others. The number of GPUs
  may change between runs.

## Choosing sizes

`--sims`, `--batch` and `--minibatch` are per GPU. With 4 GPUs an iteration has 4 times the samples and every gradient
step averages over 4 times the minibatch. Two ways to use that:

- **Same learning, faster:** divide `--batch` and `--minibatch` by the number of GPUs. Gradients are exchanged after
  every minibatch, so with very small ones the GPUs mostly wait for each other.
- **More data per step:** keep the sizes and raise the learning rate a little if learning is stable.

Measure with `torchrun --standalone --nproc_per_node=4 tools/benchmark.py --meshes ... --only ppo`. The small default
network gains less from more GPUs than a large one, because it spends more of its time on communication.

## If something goes wrong

| Symptom | Cause |
|---|---|
| Hangs at the start | Not all processes were started, or a firewall blocks the port |
| `must be the same in all processes` | The processes were started with different sizes or settings |
| `has no GPU of its own` | More processes than GPUs on this machine |
| Hangs during training | One process ended or skipped a call. `torchrun` and the starter stop the others on the same machine |
| Gloo picks the wrong network | Set `GLOO_SOCKET_IFNAME` (or `NCCL_SOCKET_IFNAME`) to the name of the network adapter |

Linux uses NCCL, Windows uses Gloo, which goes through the CPU and is slower. `BATHYSPHERE_BACKEND=gloo` forces Gloo; then
several processes may share one GPU, which is handy for testing.
