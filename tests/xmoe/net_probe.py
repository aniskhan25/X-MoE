"""Initialise RCCL and run one all-reduce, to see which network plugin RCCL picks. Run under srun with
NCCL_DEBUG=INFO and look for "Assigned NET plugin" (Libfabric/OFI is right, Socket is the fallback)."""
import os

import torch
import torch.distributed as dist

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl", rank=rank, world_size=world)
x = torch.ones(1 << 20, device="cuda")
dist.all_reduce(x)
torch.cuda.synchronize()
if rank == 0:
    print(f"all_reduce ok: {x[0].item()} (expected {world})", flush=True)
dist.destroy_process_group()
