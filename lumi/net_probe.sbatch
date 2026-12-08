#!/bin/bash
# Which libfabric/RCCL settings let the image's aws-ofi plugin start on Slingshot (instead of RCCL falling back
# to sockets)? One node, two GCDs: RCCL initialises its network plugin even on one node. Submit from the repo root.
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
echo "image $XMOE_IMAGE"

probe() {   # probe <label> <env args...>
    local label=$1; shift
    echo "=== $label"
    srun -n2 env "$@" bash -c 'export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS
        exec "$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/net_probe.py"' 2>&1 |
        grep -E "transport protocol|Couldn't|exception|Assigned NET plugin|all_reduce ok|Error" | sort | uniq -c | head -8
}

probe "lumi/env.sh as is"
probe "FI_MR_CACHE_MONITOR unset" -u FI_MR_CACHE_MONITOR
probe "FI_MR_CACHE_MONITOR=kdreg2" FI_MR_CACHE_MONITOR=kdreg2
probe "FI_MR_CACHE_MONITOR=memhooks" FI_MR_CACHE_MONITOR=memhooks
probe "FI_CXI_DISABLE_HOST_REGISTER unset" -u FI_CXI_DISABLE_HOST_REGISTER
probe "OFI_NCCL_PROTOCOL=RDMA" OFI_NCCL_PROTOCOL=RDMA
probe "image defaults (no FI_*, no NCCL_NET_GDR_LEVEL)" -u FI_MR_CACHE_MONITOR -u FI_CXI_DISABLE_HOST_REGISTER \
    -u FI_CXI_DEFAULT_CQ_SIZE -u FI_CXI_DEFAULT_TX_SIZE -u FI_CXI_RX_MATCH_MODE -u NCCL_NET_GDR_LEVEL
