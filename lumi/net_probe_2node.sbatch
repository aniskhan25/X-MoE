#!/bin/bash
# Follow-up to lumi/net_probe.sbatch. With aws-ofi-nccl (r72, r72t213) libfabric's cxi provider logs "Failed to
# find valid default rgroup and vni" and cxip_gen_auth_key fails on a one-node step, so RCCL falls back to
# sockets. Check whether Slurm gives a step spanning two nodes the Slingshot VNI it needs. Submit from the repo root.
#SBATCH -J net-probe-2n
#SBATCH -p small-g
#SBATCH -t 0:10:00
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -o net-probe-2n-%j.out
set -uo pipefail
source "${XMOE_REPO:-$PWD}/lumi/env.sh"
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1) MASTER_PORT=29500
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
echo "image $XMOE_IMAGE"

echo "=== Slingshot variables, step on one node"
srun -N1 -n1 bash -c 'env | grep -E "^SLINGSHOT|^SLURM_NETWORK" | sort; true'
echo "=== Slingshot variables, step on two nodes (rank 0)"
srun -N2 -n2 bash -c '[ "$SLURM_PROCID" = 0 ] && env | grep -E "^SLINGSHOT|^SLURM_NETWORK" | sort; true'

echo "=== all_reduce across two nodes"
srun -N2 -n2 bash -c 'export RANK=$SLURM_PROCID LOCAL_RANK=0 WORLD_SIZE=$SLURM_NTASKS
    exec singularity exec "$XMOE_SIF" python "$XMOE_REPO/tests/xmoe/net_probe.py"' 2>&1 |
    grep -E "Initializing aws-ofi|transport protocol|Couldn't|exception|Assigned NET plugin|Using network|all_reduce ok" |
    sed 's/^\[[^]]*\] //; s/nid[0-9]*:[0-9]*:[0-9]* \[[0-9]\] //' | sort | uniq -c
