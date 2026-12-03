#!/bin/bash
# The parts of Megatron's attention timer on one GCD (tests/xmoe/bench_attention.py), with flash-attention's
# CK backend (the default) and its Triton backend. Submit from the repo root.
#SBATCH -J attn-bench
#SBATCH -p small-g
#SBATCH -t 0:15:00
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -o attn-bench-%j.out
set -euo pipefail
source "${XMOE_REPO:-$PWD}/lumi/env.sh"
export TRITON_CACHE_DIR="/tmp/$USER-triton-$SLURM_JOB_ID"
"$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/bench_attention.py"
FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE "$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/bench_attention.py"
