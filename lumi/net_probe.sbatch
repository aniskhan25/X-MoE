#!/bin/bash
# Does RCCL in a given image start its aws-ofi plugin on Slingshot, or fall back to sockets? One node, two GCDs:
# RCCL initialises its network plugin even on one node. Submit from the repo root.
#
# Run 24309083 (2026-12-08) showed that no FI_* or NCCL_* setting of lumi/env.sh matters for r72t213: every
# variant failed with "Couldn't create domain. RC: -38". This run compares images and plugin options.
#SBATCH -J net-probe
#SBATCH -p small-g
#SBATCH -t 0:15:00
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -o net-probe-%j.out
set -uo pipefail
source "${XMOE_REPO:-$PWD}/lumi/env.sh"
export MASTER_ADDR=$(hostname) MASTER_PORT=29500 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
laif=/appl/local/laifs/containers
declare -A SIF=(
    [r72t213]=$XMOE_SIF
    [r72]=$laif/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-plus-u24r72f21m50t211-20261028_090706.sif
    [r64]=$laif/lumi-multitorch-u24r64f21m43t29-20261123_101228/lumi-multitorch-full-u24r64f21m43t29-20261123_101228.sif
)

probe() {   # probe <image> <label> <env args...>
    local image=$1 label=$2; shift 2
    echo "=== $image: $label"
    srun -n2 env "$@" bash -c 'export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
        exec singularity exec "$0" python "$XMOE_REPO/tests/xmoe/net_probe.py"' "${SIF[$image]}" 2>&1 |
        grep -E "Initializing aws-ofi|Using aws-ofi|transport protocol|Couldn't|exception|Assigned NET plugin|Using network|all_reduce ok|cxip|Error" |
        sed 's/^\[[^]]*\] //; s/nid[0-9]*:[0-9]*:[0-9]* \[[0-9]\] //' | sort | uniq -c | head -25
}

probe r64 "control: older plugin (aws-ofi-rccl 1.4.0)"
probe r72 "previous plus image (aws-ofi-nccl 1.21.1)"
probe r72t213 "OFI_NCCL_DISABLE_DMABUF=1" OFI_NCCL_DISABLE_DMABUF=1
probe r72t213 "libfabric cxi log" FI_LOG_LEVEL=warn FI_LOG_PROV=cxi
