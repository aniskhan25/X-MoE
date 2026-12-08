# Running X-MoE-4D on LUMI-G

A LUMI-G node has the same hardware as a Frontier node: one 64-core EPYC 7A53, 4 MI250X (8 GCDs of 64 GB), and
4 Slingshot-11 NICs attached to the GPUs. What differs is the software. On LUMI the stack runs in a LUMI AI
Factory (LAIF) container, with a venv on top for the X-MoE DeepSpeed fork and Megatron-DeepSpeed-X-MoE.

| Path | Purpose |
|---|---|
| `lumi/env.sh` | container choice, venv, modules, RCCL/libfabric and cache variables; source it everywhere |
| `lumi/xrun` | runs a command inside the container with the venv active |
| `setup_env_lumi.sh` | builds the venv (`install`), checks it (`verify`), builds Primus-Turbo (`primus`) |
| `Megatron-DeepSpeed-X-MoE/examples_xmoe_4d/scripts-lumi/` | LUMI copy of `scripts-frontier/`: template and `run_exp_training.sh` |
| `tests/xmoe/test_grouped_gemm.py` | grouped-GEMM kernels against `torch.matmul`, including experts without tokens |
| `tests/xmoe/bench_alltoall.py`, `lumi/bench_alltoall.sbatch` | all-to-all inside a node against across nodes |
| `lumi/model_flops.py` | X-MoE's FLOP formula: TFLOP/s and MFU from an iteration time |
| `lumi/primus-baseline/` | Megatron-Core MoE baseline (Primus) for the same models, from a primus-demo checkout |

## 1. Set up (once per image)

`lumi/env.sh` defaults to project `project_462000131` (it sets `SBATCH_ACCOUNT`, and `SLURM_ACCOUNT` for `srun`) and puts venvs and caches in
`/scratch/project_462000131/anisrahm` (`XMOE4D_ROOT`); export either variable before sourcing to override.

```bash
cd /scratch/project_462000131/anisrahm
git clone --recurse-submodules -b lumi https://github.com/aniskhan25/X-MoE.git && cd X-MoE
source lumi/env.sh                      # XMOE_IMAGE=r72t213 (default; ROCm 7.2.4, torch 2.13), r64 or r72
./setup_env_lumi.sh                     # login node, needs internet
srun -p small-g -N1 -n1 -c7 --gpus-per-node=1 --mem=60G -t 0:15:00 ./setup_env_lumi.sh verify
```

`verify` must report the DeepSpeed of the checkout, not the container's. The Primus-Turbo grouped GEMM is optional:
`srun -p small-g -N1 -n1 -c56 --gpus-per-node=8 --mem=0 -t 2:00:00 ./setup_env_lumi.sh primus`.

Sample data (needs internet, so on a login node):
`cd Megatron-DeepSpeed-X-MoE/examples_xmoe_4d/data && ../../../lumi/xrun bash prepare_data_ae.sh`.

## 2. Run

Source `lumi/env.sh` in the submitting shell; the job sources it again.
Jobs of up to 4 nodes go to `small-g`, larger ones to `standard-g`; `XMOE_PARTITION=dev-g` overrides it.

```bash
cd Megatron-DeepSpeed-X-MoE/examples_xmoe_4d/scripts-lumi
./run_exp_training.sh env_validate                      # 10B, 1 node, 10 iterations
./run_exp_training.sh profiling_cache X-MoE-4D          # planner profiles (63B), MBS 1..8
./run_exp_training.sh profiling_cache X-MoE-4D --model-size 173B
./run_exp_training.sh main_results                      # the 5 runs on 32 GCDs (63B)
./run_exp_training.sh loss_validate                     # 10B, 1,000 iterations, X-MoE-4D against X-MoE
./run_exp_training.sh custom --model-size 173B --nodes 36 --pp 12 --ep 8 --gbs 4608 --moe X-MoE-4D
./run_exp_training.sh custom --model-size 173B --nodes 32 --pp 1 --ep 128 --tp 2 --gbs 4096 --moe X-MoE
```

Results land in `results/<date>-results.xlsx` (now with an `MFU (%)` column) and in each job's
`logs/job_*/full_run.log`. For short runs at scale, lower the warmup that the average skips:
`custom ... --iters 8 --warmup 3`.

To use the Frontier profiles instead of measuring: `cp -r ../scripts-frontier/planner_profiling_cache_mi250x planner_profiling_cache`.
To compare: `python3 ../utils/compare_profiles.py ../scripts-frontier/planner_profiling_cache_mi250x planner_profiling_cache`.

Other measurements:

```bash
# kernels (one GCD); add USE_AITER_GROUPGEMM=True to include Primus-Turbo
srun -p small-g -N1 -n1 -c7 --gpus-per-node=1 --mem=60G -t 0:15:00 lumi/xrun python tests/xmoe/test_grouped_gemm.py
# all-to-all, EP 8 .. 8*N (power-of-two N)
sbatch -N 16 lumi/bench_alltoall.sbatch
# share of tokens the capacity limit drops (not deducted from the logged TFLOP/s)
XMOE_LOG_TOKEN_DROP=1 ./run_exp_training.sh training X-MoE-4D     # then: grep token-drop logs/job_*/rank_*.log
# Megatron-Core baseline: see lumi/primus-baseline/run_multinode.sh
```

## What changed against Frontier, and why

- **Container instead of conda on Lustre.** LUMI discourages conda on its parallel file systems; the LAIF image
  brings torch, apex, flash-attention, Triton and the aws-ofi RCCL plugin. There is no aws-ofi-rccl build stage.
- **Ranks from Slurm, not mpi4py.** Each task sets `RANK`, `LOCAL_RANK` and `WORLD_SIZE` from its own Slurm
  variables and Megatron initializes through `env://` (`--using-torchrun`), so MPI inside the container is not
  needed. The Frontier template exports these from the batch shell, where every task inherits `RANK=0`; the
  planner's per-rank checks then all see rank 0.
- **CPU binding.** Frontier's template runs `-c6` without binding. Here rank *i* of a node is pinned to the 7
  usable cores of the chiplet attached to GCD *i* (`--cpu-bind=mask_cpu:...`); the job prints the placement.
- **Network variables** move to `lumi/env.sh`: RCCL bootstraps over all four `hsn` interfaces,
  `FI_MR_CACHE_MONITOR=userfaultfd` (Frontier: `kdreg2`), `FI_CXI_DISABLE_HOST_REGISTER=1`. The queue sizes keep
  the Frontier values.
- **Removed:** the OLCF proxy, the ssh lookup of the master address, and the py-spy monitor (needs ssh).
- **Caches.** MIOpen and Triton caches go to `/tmp`, which is in RAM on LUMI-G; the torch-extension cache is per
  image, under `XMOE4D_ROOT`. After switching images, delete
  `Megatron-DeepSpeed-X-MoE/megatron/fused_kernels/build`, which is shared.

## Checks after the first job

- The placement lines show 8 ranks per node, each on its own 7-core set (`49-55`, `57-63`, `17-23`, ...).
- `rank_0.log` (`NCCL_DEBUG=INFO`) shows `NET/OFI` with the CXI provider, not `NET/Socket`.
- Slurm writes the `-o` file into `logs/job_<id>_.../`. If the directory is missing, Slurm on LUMI did not
  create it, and the analysis step finds no `.o` file.

## Schedule

Scheduled LUMI outages (LUMI status service, 2026-12-01):

- **Monday 7 December 2026, 08:00-22:00 EET:** kernel security update; no jobs run. Login nodes stay reachable.
- **11-29 January 2027:** software upgrade; LUMI is offline. It installs ROCm 7.2, after which the r64 image may
  stop working.

From 2026-12-08 the default image is r72t213, the "plus" image of 2026-12-03 with ROCm 7.2.4, torch 2.13 and
Transformer Engine. It is built for the ROCm 7.2 that LUMI moves to in January, and X-MoE and the Primus baseline
share it. The Tier 0 runs up to 2026-12-04 used r64 (ROCm 6.4.4, torch 2.9.1, the paper's stack); they stay in
the report as the cross-image reference. After the upgrade, run `env_validate` again.
