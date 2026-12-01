"""All-to-all time inside a node against across nodes, at the message sizes of the MoE layers.

X-MoE-4D's premise is that the expert-parallel all-to-all is cheap inside a node (EP 8, Infinity Fabric) and
expensive across nodes (Slingshot). This measures it directly: for every expert-parallel group size that fits
the job, contiguous blocks of EP ranks run all_to_all_single concurrently, as in training.

Launched by lumi/bench_alltoall.sbatch (8 ranks per node; RANK, LOCAL_RANK, WORLD_SIZE, MASTER_ADDR set).
"""
import os
import statistics

import torch
import torch.distributed as dist

# Bytes each rank sends in one dispatch all-to-all: tokens (MBS 1 x seq 4096) x top-k x hidden x 2 (bf16).
LAYER_BYTES = {"63B": 4096 * 6 * 5120 * 2, "173B/537B/1T": 4096 * 8 * 7168 * 2}
SWEEP_MB = [1, 4, 16, 64, 128]
WARMUP, ITERS = 5, 20


def time_alltoall(nbytes, group, group_size):
    n = nbytes // 2 // group_size * group_size          # bf16 elements, divisible by the group size
    send = torch.randn(n, dtype=torch.bfloat16, device="cuda")
    recv = torch.empty_like(send)
    times = []
    for i in range(WARMUP + ITERS):
        dist.barrier()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        dist.all_to_all_single(recv, send, group=group)
        end.record()
        torch.cuda.synchronize()
        if i >= WARMUP:
            times.append(start.elapsed_time(end))
    # The slowest group sets the pace in training.
    t = torch.tensor(statistics.median(times), device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()

    sizes = [(f"{mb} MB", mb << 20) for mb in SWEEP_MB] + [(f"{k} layer", b) for k, b in LAYER_BYTES.items()]
    ep = 8
    if rank == 0:
        print(f"{'EP':>5} {'nodes':>5}  {'message per rank':<18} {'ms':>8} {'GB/s per rank':>14}")
    while ep <= world and world % ep == 0:
        # new_group is collective: every rank creates every group, then keeps its own.
        groups = [dist.new_group(list(range(s, s + ep))) for s in range(0, world, ep)]
        for label, nbytes in sizes:
            ms = time_alltoall(nbytes, groups[rank // ep], ep)
            if rank == 0:
                print(f"{ep:>5} {max(ep // 8, 1):>5}  {label:<18} {ms:>8.2f} {nbytes / ms / 1e6:>14.1f}", flush=True)
        ep *= 2
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
