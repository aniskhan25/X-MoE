#!/bin/bash
# All-to-all inside a node against across nodes (tests/xmoe/bench_alltoall.py). Use a power-of-two node count:
#   source lumi/env.sh
#   sbatch -N 16 lumi/bench_alltoall.sbatch     # EP 8 .. 128
#SBATCH -J a2a-bench
#SBATCH -p standard-g
#SBATCH -t 0:20:00
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -o a2a-bench-%j.out
set -euo pipefail
source "${XMOE_REPO:-$PWD}/lumi/env.sh"   # run from the repo root (sbatch there, or FirecREST working_dir)
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1) MASTER_PORT=29500
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
CPU_BIND="mask_cpu:0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000"

srun -c7 --cpu-bind=$CPU_BIND bash -c '
    export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
    exec "$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/bench_alltoall.py"'
