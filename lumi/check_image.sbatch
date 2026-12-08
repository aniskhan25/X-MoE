#!/bin/bash
# One-GCD checks of the image lumi/env.sh selects: imports and paths (setup_env_lumi.sh verify), grouped-GEMM
# correctness (tests/xmoe/test_grouped_gemm.py) and the attention breakdown (tests/xmoe/bench_attention.py).
# Run after setup_env_lumi.sh, from the repo root.
#SBATCH -J check-image
#SBATCH -p small-g
#SBATCH -t 0:25:00
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH -o check-image-%j.out
set -uo pipefail
source "${XMOE_REPO:-$PWD}/lumi/env.sh"
export TRITON_CACHE_DIR="/tmp/$USER-triton-$SLURM_JOB_ID"
echo "=== image $XMOE_IMAGE: $XMOE_SIF"
status=0
"$XMOE_REPO/setup_env_lumi.sh" verify || status=1
echo "=== grouped GEMM"
"$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/test_grouped_gemm.py" || status=1
echo "=== attention"
"$XMOE_REPO/lumi/xrun" python "$XMOE_REPO/tests/xmoe/bench_attention.py" || status=1
exit $status
