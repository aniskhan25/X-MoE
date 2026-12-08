#!/bin/bash
# Megatron-Core MoE baseline through Primus on several LUMI-G nodes. This is primus-demo/run.sh extended from
# one node to many: one launcher task per node; each starts its 8 workers with torchrun (primus-cli direct).
#
#   source lumi/env.sh
#   (PRIMUS_DEMO: a primus-demo checkout where `bash setup.sh` has run; lumi/env.sh defaults it to
#    /scratch/project_462000131/anisrahm/primus-demo)
#   sbatch -N 4 lumi/primus-baseline/run_multinode.sh lumi/primus-baseline/moe_63b.yaml
#
# Uses the image lumi/env.sh selects (default r72t213, a "plus" image with Transformer Engine), so X-MoE and
# this baseline share one stack. Primus v26.10.0 with its own Megatron-LM (third_party).
# Compare its iteration time with X-MoE-4D through lumi/model_flops.py, which applies X-MoE's FLOP formula;
# the TFLOP/s that Megatron Core prints use its own formula.
#SBATCH -J primus-moe
#SBATCH -p standard-g
#SBATCH -t 1:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -o primus-moe-%j.out
set -euo pipefail
CONFIG=$(realpath "${1:?usage: sbatch ... run_multinode.sh <config.yaml>}")
source "${XMOE_REPO:-$PWD}/lumi/env.sh"   # run from the repo root (sbatch there, or FirecREST working_dir)
DEMO_ROOT=$(realpath "${PRIMUS_DEMO:?set PRIMUS_DEMO to your primus-demo checkout}")
[ -d "$DEMO_ROOT/Primus" ] || { echo "run 'bash setup.sh' in $DEMO_ROOT first" >&2; exit 1; }

# Create the venv once, before the nodes start (they would race to create it).
singularity exec "$XMOE_SIF" bash -c '[ -d "$1/.venv-$2" ] || python -m venv --system-site-packages "$1/.venv-$2"' bash "$DEMO_ROOT" "$XMOE_IMAGE"

# Resolved here: scontrol is not available inside the container.
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1) MASTER_PORT=29500

srun --kill-on-bad-exit=1 singularity exec "$XMOE_SIF" bash -c '
set -euo pipefail
DEMO_ROOT="$1"; CONFIG="$2"
source "$DEMO_ROOT/.venv-$XMOE_IMAGE/bin/activate"
cd "$DEMO_ROOT/Primus"
export PYTHONPATH="$PWD/third_party/Megatron-LM:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PRIMUS_WORKSPACE="$DEMO_ROOT/output"
export PRIMUS_SKIP_PIP=1 PRIMUS_AUTO_INSTALL=0 PRIMUS_AUTO_DEPS_SYNC=0
export NNODES=$SLURM_NNODES NODE_RANK=$SLURM_NODEID GPUS_PER_NODE=8 OMP_NUM_THREADS=7
exec bash runner/primus-cli direct -- train pretrain --config "$CONFIG" --backend_path "$PWD/third_party/Megatron-LM"
' bash "$DEMO_ROOT" "$CONFIG"
