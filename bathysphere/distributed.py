"""Training on several GPUs, in one machine or in a cluster.

One process per GPU, started by torchrun or bathysphere.launch. Every process simulates its own matches; the learner
averages gradients and statistics, so all processes hold the same network at any time. In a normal start everything here
does nothing.

    torchrun --standalone --nproc_per_node=4 examples/train.py ...          # Linux
    python -m bathysphere.launch --gpus 4 examples/train.py ...             # Windows (and Linux)
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as td


@dataclass
class Distributed:
    rank: int = 0
    world_size: int = 1

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def sum_(self, x: torch.Tensor) -> torch.Tensor:
        """Sum over all processes, in place."""
        if self.enabled:
            if x.is_cuda and td.get_backend() == "gloo":    # Gloo crashes on CUDA tensors on Windows (PyTorch 2.11)
                host = x.cpu()
                td.all_reduce(host)
                x.copy_(host)
            else:
                td.all_reduce(x)
        return x

    def mean_(self, x: torch.Tensor) -> torch.Tensor:
        """Average over all processes, in place."""
        if self.enabled:
            self.sum_(x).div_(self.world_size)
        return x

    @torch.no_grad()
    def broadcast_model(self, model: torch.nn.Module):
        """Every process continues with the weights of process 0."""
        if self.enabled:
            for t in model.state_dict().values():
                td.broadcast(t, src=0)

    def broadcast_object(self, obj):
        """Returns the object of process 0 (anything picklable) in every process."""
        if not self.enabled:
            return obj
        box = [obj]
        td.broadcast_object_list(box, src=0)
        return box[0]

    def check_equal(self, name: str, value):
        """Raises in every process if `value` is not the same everywhere (it would hang or diverge later)."""
        if self.enabled:
            values = [None] * self.world_size
            td.all_gather_object(values, value)
            if any(v != values[0] for v in values):
                raise ValueError(f"{name} must be the same in all processes, got {values}")

    def close(self):
        if self.enabled and td.is_initialized():
            td.destroy_process_group()


def init_distributed(backend: str | None = None) -> Distributed:
    """Call once at the start, before creating any Env. Selects the GPU of this process.

    backend: 'nccl' (default on Linux) or 'gloo' (default on Windows, where NCCL does not exist; slower). The environment
    variable BATHYSPHERE_BACKEND overrides the default. With gloo several processes may share one GPU, for tests.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return Distributed()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ.get("LOCAL_RANK", "0"))
    backend = backend or os.environ.get("BATHYSPHERE_BACKEND") or ("gloo" if os.name == "nt" else "nccl")
    n_gpus = torch.cuda.device_count()
    if n_gpus:
        if local_rank >= n_gpus and backend != "gloo":
            raise RuntimeError(f"process {local_rank} on this machine has no GPU of its own ({n_gpus} found); "
                               "use --nproc_per_node=<number of GPUs>")
        torch.cuda.set_device(local_rank % n_gpus)
    if os.name == "nt":
        os.environ.setdefault("USE_LIBUV", "0")    # PyTorch for Windows is built without libuv
    td.init_process_group(backend=backend, rank=rank, world_size=world_size)
    return Distributed(rank, world_size)
