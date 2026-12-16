#!/bin/bash
# All-to-all inside a node against across nodes (tests/xmoe/bench_alltoall.py). One job sweeps EP 8, 16, ..
# 8 x nodes; 16 nodes reaches the paper's EP 128. Submit from the repo root (FirecREST: working_dir = repo root);
# `sbatch -N 4 lumi/bench_alltoall.sbatch` overrides the node count.
#
# The sweep runs three times: the plugin's default protocol (SENDRECV); the same without lumi/env.sh's
# NCCL_SOCKET_IFNAME / NCCL_NET_GDR_LEVEL (LAIF issue #28 asks whether the newer images still need them); and the
# default again, for the run-to-run spread. Rank 0 logs which network plugin RCCL picks ("Using network").
#SBATCH -J a2a-bench
#SBATCH -p standard-g
#SBATCH -N 16
#SBATCH -t 0:20:00
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -o a2a-bench-%j.out
set -uo pipefail
source "${XMOE_REPO:-$PWD}/lumi/env.sh"   # run from the repo root (sbatch there, or FirecREST working_dir)
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
CPU_BIND="mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000"
echo "image $XMOE_IMAGE, $SLURM_JOB_NUM_NODES nodes: $SLURM_JOB_NODELIST"

sweep() {   # sweep <label> <port> <env args...>
    local label=$1 port=$2; shift 2
    echo "=== $label"
    # env's options (-u) must come before its assignments.
    srun -c7 --cpu-bind=$CPU_BIND env "$@" MASTER_PORT=$port bash -c '
        export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
        [ "$RANK" = 0 ] && export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
        exec "$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/bench_alltoall.py"' 2>&1 |
        sed -E 's/^\[[^]]*\] //; s/^nid[0-9]*:[0-9]*:[0-9]* \[[0-9]+\] //' |
        grep -E "^ +EP |^ +[0-9]+ +[0-9]+ |Using network|Assigned NET plugin|transport protocol|Couldn.t|rror|Traceback" |
        awk '!seen[$0]++'
    return "${PIPESTATUS[0]}"
}

status=0
# OFI_NCCL_PROTOCOL=RDMA is not run: in job 24555132 it failed at the first collective with
# "NET/OFI fi_writedata failed; RC: -38, Error: Function not implemented" (the cxi provider lacks it).
sweep "default (SENDRECV)" 29500 || status=1
sweep "default, without NCCL_SOCKET_IFNAME and NCCL_NET_GDR_LEVEL" 29502 -u NCCL_SOCKET_IFNAME -u NCCL_NET_GDR_LEVEL || status=1
sweep "default (SENDRECV), repeat" 29501 || status=1
exit $status
