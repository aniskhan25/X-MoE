# X-MoE-4D environment on LUMI-G. Source it, in the login shell and in batch scripts:
#
#   source lumi/env.sh                          # default image: r72t213
#   XMOE_IMAGE=r64 source lumi/env.sh           # an older image
#
# Defaults: project_462000131, with venvs and caches in /scratch/project_462000131/anisrahm. Override with
# SBATCH_ACCOUNT and XMOE4D_ROOT.
#
# r72t213: LUMI AI Factory "plus" image of 2026-12-03 with ROCm 7.2.4, torch 2.13, Triton 3.7.1, flash-attn
#          2.8.3 and Transformer Engine 2.19. The default from 2026-12-08: X-MoE and the Primus baseline run on
#          the same stack, which survives the January 2027 maintenance (LUMI moves to ROCm 7.2).
# r64:     "full" image with ROCm 6.4.4 and torch 2.9.1, the closest match to the paper's Frontier stack
#          (ROCm 6.4.1, torch 2.9.1). Tier 0 runs up to 2026-12-04 used it.
# r72:     the previous "plus" image (2026-10-28, torch 2.11), the one primus-demo was written for.
# Each image gets its own venv and extension caches, because compiled extensions differ between them.

XMOE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export XMOE_REPO
export SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-project_462000131}"          # read by sbatch
export SLURM_ACCOUNT="${SLURM_ACCOUNT:-$SBATCH_ACCOUNT}"               # srun
export SALLOC_ACCOUNT="${SALLOC_ACCOUNT:-$SBATCH_ACCOUNT}"             # salloc
export XMOE4D_ROOT="${XMOE4D_ROOT:-/scratch/project_462000131/anisrahm}"
export PRIMUS_DEMO="${PRIMUS_DEMO:-$XMOE4D_ROOT/primus-demo}"
export XMOE_IMAGE="${XMOE_IMAGE:-r72t213}"

_laif=/appl/local/laifs/containers
case "$XMOE_IMAGE" in
    r64) export XMOE_SIF="$_laif/lumi-multitorch-u24r64f21m43t29-20261123_101228/lumi-multitorch-full-u24r64f21m43t29-20261123_101228.sif" ;;
    r72t213) export XMOE_SIF="$_laif/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-plus-u24r72f21m50t213-20261203_155213.sif" ;;
    r72) export XMOE_SIF="$_laif/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-plus-u24r72f21m50t211-20261028_090706.sif" ;;
    *)   echo "lumi/env.sh: XMOE_IMAGE must be r72t213, r64 or r72 (got '$XMOE_IMAGE')" >&2; return 1 ;;
esac
unset _laif
[ -f "$XMOE_SIF" ] || echo "lumi/env.sh: WARNING: $XMOE_SIF not found; list the images with: ls /appl/local/laifs/containers/" >&2

export XMOE_VENV="$XMOE4D_ROOT/venv-$XMOE_IMAGE"
export TORCH_EXTENSIONS_DIR="$XMOE4D_ROOT/torch-extensions-$XMOE_IMAGE"
# Build JIT extensions (Megatron fused kernels, DeepSpeed ops) for MI250X only. Unset, torch builds for all
# 11 ROCm targets it supports: 13 of the 15 minutes of the first env_validate run went into that.
export PYTORCH_ROCM_ARCH=gfx90a

module --force purge
module load Local-LAIF lumi-aif-singularity-bindings

# --- Network (RCCL over Slingshot-11). The container ships the aws-ofi plugin. ---
# With aws-ofi-nccl (r72, r72t213) RCCL logs "Using network Socket" in one-node jobs: Slurm gives a step that
# stays on one node no Slingshot VNI (no SLINGSHOT_VNIS), so libfabric's cxi provider cannot open a domain. That
# is harmless, because GPUs in a node talk over xGMI. Steps that span nodes get a VNI and use "Libfabric"
# (lumi/net_probe.sbatch, lumi/net_probe_2node.sbatch; jobs 24309083, 24309393, 24309876). r64's aws-ofi-rccl
# 1.4.0 opens the domain without a VNI. To check a multi-node run, grep rank_0.log for "Using network".
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3   # without it, RCCL bootstraps over the management NIC
export NCCL_NET_GDR_LEVEL=PHB
export FI_MR_CACHE_MONITOR=userfaultfd          # Frontier uses kdreg2; check that LUMI's libfabric supports it before switching
export FI_CXI_DISABLE_HOST_REGISTER=1           # avoids RCCL deadlocks (HPE RCCL tuning guide)
export FI_CXI_DEFAULT_CQ_SIZE=524288            # the next three are the Frontier template's values
export FI_CXI_DEFAULT_TX_SIZE=16384
export FI_CXI_RX_MATCH_MODE=hybrid

# MIOpen and Triton caches go to node-local /tmp: MIOpen's database fails on Lustre (file locking).
# /tmp on LUMI-G is in RAM and counts against the job's memory.
export MIOPEN_USER_DB_PATH="/tmp/$USER-miopen-${SLURM_JOB_ID:-0}"
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
