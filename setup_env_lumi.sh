#!/bin/bash
# Build the X-MoE-4D environment on LUMI-G: a venv on top of a LUMI AI Factory container.
# The container already has torch, apex, flash-attention, Triton and the RCCL network plugin. The venv adds
# the X-MoE DeepSpeed fork and Megatron-DeepSpeed-X-MoE as editable installs; the fork shadows the
# container's DeepSpeed.
#
#   source lumi/env.sh            # XMOE_IMAGE=r72t213 (default), r64 or r72; account project_462000131,
#                                 # venvs in /scratch/project_462000131/anisrahm (see lumi/env.sh)
#   ./setup_env_lumi.sh                                   # login node: venv + installs (needs internet)
#   srun -p small-g -N1 -n1 -c7 --gpus-per-node=1 --mem=60G -t 0:15:00 ./setup_env_lumi.sh verify
#   srun -p small-g -N1 -n1 -c56 --gpus-per-node=8 --mem=0 -t 2:00:00 ./setup_env_lumi.sh primus
#
# The primus stage is optional (the Composable Kernel grouped GEMM, --use-groupedGEMM without --use-triton).
# It builds on a compute node because the login nodes have no GPU.
set -euo pipefail
cd "$(dirname "$0")"
: "${XMOE_SIF:?source lumi/env.sh first}"
[ -f "$XMOE_SIF" ] || { echo "container not found: $XMOE_SIF" >&2; exit 1; }

in_container() { singularity exec "$XMOE_SIF" bash -c "set -euo pipefail; $1"; }

case "${1:-install}" in
install)
    git submodule update --init
    in_container '
        [ -d "$XMOE_VENV" ] || python -m venv --system-site-packages "$XMOE_VENV"
        source "$XMOE_VENV/bin/activate"
        export DS_ACCELERATOR=cuda DS_BUILD_OPS=0   # ops are JIT-compiled on first use, as on Frontier
        pip install --no-build-isolation -e .
        pip install --no-build-isolation -e Megatron-DeepSpeed-X-MoE
        pip install six nltk pandas openpyxl matplotlib tensorboard
    '
    echo "Installed into $XMOE_VENV. Next: run the verify stage on a GPU node."
    ;;
verify)
    lumi/xrun python - <<'PY'
import importlib, os, sys
import torch
print(f"torch {torch.__version__}  hip {torch.version.hip}  gpus {torch.cuda.device_count()}")
assert torch.cuda.is_available(), "no GPU visible: run this stage on a GPU node"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
torch.cuda.synchronize(); (x @ x).sum().item()
print(f"device: {torch.cuda.get_device_name(0)}  arch {torch.cuda.get_device_properties(0).gcnArchName}")

import deepspeed
repo = os.path.realpath(".")
print(f"deepspeed {deepspeed.__version__} from {deepspeed.__file__}")
assert os.path.realpath(deepspeed.__file__).startswith(repo), "the container's DeepSpeed shadows the X-MoE fork"
import megatron, megatron.core   # the image's Megatron-Core also installs as `megatron`
for m in (megatron, megatron.core):
    print(f"{m.__name__} from {m.__file__}")
    assert m.__file__ and os.path.realpath(m.__file__).startswith(repo), \
        f"{m.__name__} does not come from the checkout (the image's Megatron-Core shadows it)"

for mod in ("megatron", "apex.normalization.fused_layer_norm", "apex.optimizers",
            "apex.contrib.layer_norm.layer_norm", "flash_attn.flash_attn_interface", "triton", "mpi4py"):
    try:
        m = importlib.import_module(mod)
        print(f"  [ok] {mod:<40} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"  [--] {mod:<40} {e}")
from flash_attn.flash_attn_interface import flash_attn_varlen_func  # used by --use-flash-attn-v2
import flash_attn; print(f"flash_attn {flash_attn.__version__} (Frontier build: 2.8.3)")
try:
    import primus_turbo.pytorch as turbo
    print(f"primus_turbo from {turbo.__file__}")
except Exception as e:
    print(f"primus_turbo not importable ({e}); only needed for the PrimusGroupGEMM variant")
PY
    ;;
primus)
    # Use the image's primus_turbo if it has one (the r72 plus image may), otherwise build the X-MoE fork,
    # which adds gfx90a (MI250X). The fork's frontier_setup.sh is not used: it pins triton==3.4 and
    # setuptools==69.5.1 over the container's versions, and sets Cray compiler wrappers.
    if lumi/xrun python -c 'import primus_turbo.pytorch' 2>/dev/null; then
        lumi/xrun python -c 'import primus_turbo, sys; print("primus_turbo already in the image:", primus_turbo.__file__)'
        echo "Check it supports gfx90a with tests/xmoe/test_grouped_gemm.py before using it." >&2
        exit 0
    fi
    git -C primus_turbo submodule update --init --recursive
    lumi/xrun bash -c '
        cd primus_turbo
        pip install hipify_torch@git+https://github.com/ROCm/hipify_torch.git
        CC=hipcc CXX=hipcc GPU_ARCHS=gfx90a MAX_JOBS=${SLURM_CPUS_PER_TASK:-16} pip install --no-build-isolation -e . -v
        python -c "import primus_turbo.pytorch"
    '
    ;;
*)
    echo "usage: $0 [install|verify|primus]" >&2; exit 1 ;;
esac
