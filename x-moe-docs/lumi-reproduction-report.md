# X-MoE-4D on LUMI-G: reproduction report

Status: **code audit done; no LUMI run yet.** The LUMI columns are filled in tier by tier
(see `x-moe-docs/lumi-guide.md` for the commands). Each tier needs a go/no-go before the next.

## 1. Claims and LUMI results

MFU = TFLOP/s per GCD / 191.5. Paper values are from the README and `blogs/x-moe-4d/README.md`.

| # | Claim (Frontier) | Paper | LUMI | Ratio | Verdict |
|---|---|---|---|---|---|
| 1 | 1T, X-MoE-4D, 960 GCDs | 24.8 % MFU, 45.5 PFLOP/s | | | |
| 2 | 1T, X-MoE, 1,024 GCDs | 10.4 % MFU, 20.3 PFLOP/s | | | |
| 3 | 537B, X-MoE-4D against X-MoE | 35.4 % against 11.7 % | | | |
| 4 | 173B weak scaling, X-MoE-4D, up to 1,152 GCDs | 36 % MFU | | | |
| 5 | 173B weak scaling, X-MoE, 256 → 1,024 GCDs | 15.4 % → 9.4 % | | | |
| 6 | 173B strong scaling, 19,200 seq., X-MoE-4D 288 → 2,304 GCDs | 325.7 s → 43.1 s | | | |
| 7 | Same, X-MoE 256 → 2,048 GCDs | 747.1 s → 139.6 s | | | |
| 8 | ELM-PP plan against full recompute, 480 GCDs | +6.4 % (537B), +15.3 % (1T) | | | |
| 9 | EP sweep, time per layer | 84 ms (EP 8) → 241 (EP 128) → 501 ms (EP 512) | | | |
| 10 | Run-to-run spread, 1T | 0.4 % (X-MoE-4D) against 11.8 % (X-MoE) | | | |
| 11 | 63B on 32 GCDs (`main_results`) | not in the paper | | | |
| 12 | Megatron-Core MoE (Primus) on the same layouts | not in the paper | | | |

## 2. Findings from the code audit (no GPU time)

**The headline numbers are consistent with the logged formula.** `lumi/model_flops.py` reproduces
`megatron/utils.py:throughput_calculator`. 45.5 PFLOP/s on 960 GCDs is 47.4 TFLOP/s per GCD, 24.75 % MFU, and
a 74.8 s iteration at GBS 4,096. X-MoE's 20.3 PFLOP/s on 1,024 GCDs is a 167.8 s iteration. The formula is the
standard Megatron one (projections, attention, top-k expert GEMMs, LM head, backward = 2 × forward, recomputation
not counted), and the 191.5 TFLOP/s peak is the MI250X's 383 TFLOP/s BF16 split over its two GCDs.

**Caveats for reading them:**
- **Per GCD against total.** The 173B strong-scaling speedup of 3.24× compares 2,304 GCDs with 2,048. Per GCD it is
  58.6 against 20.4 TFLOP/s, 2.88×. The 1T comparison (960 against 1,024 GCDs) favours X-MoE-4D slightly the other way.
- **Attention is counted over the full s × s matrix** although training is causal. That is 10.4 % of the FLOPs of
  the 1T model. Counting it causal lowers the 1T MFU from 24.8 % to 23.5 %. This is the common convention and applies
  to every system, so the ratios do not change.
- **Dropped tokens are counted as computed.** X-MoE and X-MoE-4D run with token dropping at capacity factor 1.25
  (`MOE_DROP_TOKEN=true`; the template passes `--moe-train-capacity-factor` twice, 1.0 then 1.25, and the last one
  wins). The padding-free path skips dropped tokens, but the FLOP count assumes every token reaches its top-k experts.
  `XMOE_LOG_TOKEN_DROP=1` (added in `deepspeed/moe/moe_v2.py`) measures the share on LUMI. In 15-iteration runs from
  random initialisation the router is still unbalanced, so the share may not be small. DeepSpeed-MoE pads to capacity
  instead, so it computes more than it is credited for.
- **Baseline tuning.** Each baseline's layout is fixed in the scripts (for example X-MoE 173B: EP 128, TP 2 on 256
  GCDs). Whether these are its best configurations is checked with a small EP/TP sweep at Tier 2.

**Bugs and risks found:**
1. Primus-Turbo fork (`primus_turbo/csrc/kernels/grouped_gemm/ck_grouped_gemm.cu:305-312`): the step that zeroes the
   weight gradient of experts without tokens is commented out, and the buffer comes from `at::empty`. Tested by
   `tests/xmoe/test_grouped_gemm.py`. It affects the `PrimusGroupGEMM` variant only. `autorun_frontier.sh` uses that
   variant for all three 537B planner-ablation runs (claim 8) and lists it first for the 1T run on 960 GCDs (claim 1).
2. `frontier_xmoe_4d.slurm.template:416-418` exports `RANK`, `WORLD_SIZE`, `LOCAL_RANK` from the batch shell, so
   every task sees rank 0 before Megatron overwrites them. The planner's rank-0 checks and its GPU-memory probe
   (`deepspeed/moe/planner/memory_calculator.py`) then run on every rank as rank 0. Fixed in the LUMI template.
3. `autorun_frontier.sh` leaves `{{COLLECT_PROFILING_CACHE}}`, and in the EP path `{{RUN_PLANNER}}`, `{{UNEVEN_PP}}`
   and `{{DYNAMIC_CHECKPOINT}}`, unfilled, and never overrides the 10-minute walltime. Not ported; the LUMI
   launcher's `custom` mode replaces it.
4. The Frontier template has no CPU binding (`-c6`) and requests no GPUs in `#SBATCH`.
5. The strong-scaling batch (19,200 sequences) and the 173B weak-scaling batches are not in the scripts.
6. ELM-PP may change the global batch (`effective_global_batch_size`); compare the batch each run actually used.

## Tier 0 runs (one node, r64 image)

| Job | What | Result |
|---|---|---|
| 24208001 | Grouped-GEMM correctness (`tests/xmoe/test_grouped_gemm.py`), Triton path | Pass. Relative error 1.7e-3; experts with no tokens get a gradient of exactly 0 |
| 24207994 | `env_validate`, first try | Failed at start: FirecREST's `SLURM_SUBMIT_DIR` is not the job's working directory. The checkout path is now written into the job script |
| 24212845 | `env_validate`: 10B, PP2×EP4, GBS 64, 10 iterations | Pass. Loss 11.034 → 10.989. Iterations 2–10 take 5.9–7.4 s at 20.5–25.8 TFLOP/s per GCD, 10.7–13.5 % MFU on the last stage. Peak memory 26.6 GB reserved. Each rank is bound to the 7 cores of the CCD next to its GCD. RCCL 2.22.3 uses aws-ofi-rccl 1.4.0 on the `cxi` provider (Slingshot), not sockets |

The first `env_validate` spent 796 s of its 15 minutes compiling Megatron's fused kernels for 11 GPU targets.
`lumi/env.sh` now sets `PYTORCH_ROCM_ARCH=gfx90a`, and the build is cached in the checkout after the first run.

### Image switch to r72t213 (2026-12-08)

The user switched the work to the LAIF plus image of 2026-12-03 (ROCm 7.2.4, torch 2.13, flash-attn 2.8.3,
Transformer Engine 2.19, aws-ofi-nccl 1.23.0).

| Job | What | Result |
|---|---|---|
| 24308905 | `lumi/check_image.sbatch`: imports, grouped GEMM, attention | Pass. flash-attn 2.8.3 runs at the same 87 TFLOP/s as 2.8.4, so the attention gap to Frontier is not the flash-attn version |
| 24308906 | `env_validate` | Pass. 23.5 TFLOP/s per GCD (12.3 % MFU) against about 23 on r64. Loss is the same to four digits (11.0338 → 10.9895) |
| 24309083, 24309393 | One-node network probes | RCCL falls back to sockets with aws-ofi-nccl 1.21.1 and 1.23.0, whatever the FI_* and NCCL_* settings: libfabric cxi finds no VNI (`cxip_gen_auth_key failed: -38`). r64's aws-ofi-rccl 1.4.0 works |
| 24309876 | Two-node network probe | A step over two nodes gets `SLINGSHOT_VNIS` and RCCL uses the Libfabric plugin. The socket fallback happens only in one-node jobs, where it does not matter |

The plugin uses its SENDRECV protocol by default. `OFI_NCCL_PROTOCOL=RDMA` is a tuning candidate for multi-node runs.

## 3. Frontier against LUMI profiles

Single-node per-layer forward times (`utils/compare_profiles.py`), LUMI / Frontier:

| Model shape | GEMM | all-to-all | Notes |
|---|---|---|---|
| 63B (d5120, e128) | 0.99 (0.96–1.02) | 0.93 (1.02 at MBS 1 → 0.80 at MBS 8) | Expert GEMMs 0.80, attention 1.39, QKV and output projections 0.97–0.98. Jobs 24213264–72 |
| 63B, r72t213 image | 0.95 (0.94–0.99) | 0.93 (0.98 at MBS 1 → 0.82 at MBS 8) | Against the r64 LUMI profiles: total GEMM 0.98, all-to-all 1.02, every part within ±8 %. The image switch does not change the one-node profile. Jobs 24310137, 24310143–49 |
| 173B (d7168, e256), r72t213, MBS 1–7 | 0.92 (1.05 at MBS 1 → 0.82 at MBS 7) | 0.90 (1.18 → 0.70) | Expert GEMMs 0.72 (1.02 → 0.51), attention 1.40, QKV and output projections 0.96. Jobs 24310151–57 |
| 173B, MBS 8 | — | — | Job 24310158 ran out of GPU memory on rank 0 at iteration 5 (58.9 GB reserved, a 6.1 GB allocation failed). The profile it wrote came from 4 warm-up iterations and was removed. The job still ended COMPLETED; the job script now exits with the training status and writes no profile after a failure |
| 1T (d7168, e512) | | | |

### Attention on one GCD (`tests/xmoe/bench_attention.py`, jobs 24230080, 24230262, 24230550)

Megatron's `attn_gemm` timer covers the rotary embedding, the layout copies and the flash-attention forward. At
the 63B shape (40 heads, seq 4096, causal, bf16), micro-batch 1:

| Part | Time (ms) |
|---|---|
| Rotary embedding on q and k, eager PyTorch | 1.55 |
| flash-attn 2.8.4 forward, CK backend (default) | 1.97 (87 TFLOP/s) |
| flash-attn 2.8.4 forward, Triton backend | 3.83 (45 TFLOP/s) |

- Keep the CK backend.
- The rotary embedding is about 40 % of the attention timer.
- apex's fused RoPE kernel, which ships in the container, gives the same output and gradient bit for bit,
  including on the strided QKV views used in training. Forward + backward per tensor is 1.66 → 0.41 ms at
  micro-batch 1 and 12.8 → 3.6 ms at micro-batch 8.
- The kernel is enabled with `XMOE_FUSED_ROPE=1`; it is off by default, so reproduction runs keep the original
  code.
- The remaining gap to Frontier's attention timer (LUMI 5.0 ms against Frontier 3.8 ms at micro-batch 1) cannot
  be attributed without Frontier access. One possible cause is flash-attn 2.8.3 built from source there against
  2.8.4 prebuilt here.

Per-layer forward time over MBS 1–8 matches Frontier within ±4 %, so the planner's cost model carries over to
LUMI without re-profiling. The components do not match, though:
- Expert GEMMs are 20 % faster on LUMI.
- Attention is 39 % slower.
- The all-to-all inside a node is up to 20 % faster at large micro-batches.

These point at the software stack (ROCm 6.4, flash-attn 2.8.4, RCCL 2.22.3 in the container), not the
hardware. For the 63B shape the planner would see almost the same totals, so its plans should not change.

173B on r72t213: LUMI is faster than Frontier from MBS 3 up, by 18 % in GEMM time and 30 % in all-to-all
time at MBS 7. Most of it is the expert GEMMs: on Frontier their time per layer grows faster than the
micro-batch (×7.4 from MBS 1 to 7), on LUMI slower (×3.7). Attention is again 40 % slower. Unlike 63B, the
totals differ enough that the planner would see cheaper large micro-batches on LUMI, so plans for 173B should
use the LUMI profiles (`scripts-lumi/planner_profiling_cache_lumi_r72t213`, 15 files) rather than Frontier's.
Frontier's 173B MBS 8 profile exists, so that micro-batch fit there; on LUMI with r72t213 it does not, which
the planner's memory model must reflect at Tier 2.

### All-to-all inside and across nodes (`lumi/bench_alltoall.sbatch`, jobs 24555132, 24555717)

16 nodes on `standard-g`, r72t213. Each EP group of contiguous ranks runs `all_to_all_single` at the same time
as the others, as in training; the time is the median of 20 iterations on the slowest group. RCCL uses the
Libfabric plugin (aws-ofi-nccl, SENDRECV protocol) on every run. Time per all-to-all at the message each rank
sends for one layer at MBS 1:

| EP | Nodes | 63B (252 MB) | 173B / 537B / 1T (470 MB) | GB/s per rank (173B) | Against EP 8 |
|---|---|---|---|---|---|
| 8 | 1 | 3.9 ms | 6.8 ms | 69 | 1× |
| 16 | 2 | 14.5 ms | 24.6 ms | 19.1 | 3.6× |
| 32 | 4 | 25.7 ms | 43.0 ms | 10.9 | 6.3× |
| 64 | 8 | 33.4 ms | 54.0 ms | 8.7 | 7.9× |
| 128 | 16 | 29.4 ms | 53.9 ms | 8.7 | 7.9× |

- The paper's premise holds on LUMI: once the all-to-all leaves the node it is 3.6× slower at 2 nodes and
  about 8× slower from 8 nodes on. Across nodes each node moves 70–76 GB/s, about three quarters of its four
  NICs' 100 GB/s.
- Four all-to-alls per layer (forward and backward dispatch and combine) would add 100 ms (63B shape) to
  190 ms (173B shape) per layer at EP 128 against EP 8. The paper's EP sweep grows by 157 ms per layer
  (84 → 241 ms), the same order.
- Three sweeps in two jobs agree within 2 % at layer-size messages.
- Small messages (1–16 MB) take about 10 ms at EP 64 but 1–2 ms at EP 128, in all three sweeps. This does not
  affect layer-size messages and is not explained yet.
- `OFI_NCCL_PROTOCOL=RDMA` fails at the first collective (`fi_writedata failed; RC: -38, Function not
  implemented`): the Slingshot provider does not support it, so SENDRECV is the only protocol.
- Dropping `NCCL_SOCKET_IFNAME` and `NCCL_NET_GDR_LEVEL` changes nothing (within 2 %) on r72t213. `lumi/env.sh`
  keeps them: they are harmless and the r64 image needs them.

## 4. LUMI-specific tuning

| Change | Baseline | Result |
|---|---|---|
| CPU binding against none (`-c6`) | | |
| `FI_MR_CACHE_MONITOR` userfaultfd against kdreg2 | | |
| `NCCL_CROSS_NIC`, FI_CXI queue sizes | | |
| `OFI_NCCL_PROTOCOL=RDMA` against the default SENDRECV (r72t213) | SENDRECV | RDMA not supported by the cxi provider; job fails |
| Without `NCCL_SOCKET_IFNAME`, `NCCL_NET_GDR_LEVEL` (r72t213) | env.sh settings | No change in all-to-all time, EP 8–128 |
| Planner re-profiled on LUMI against Frontier profiles | | |
| Placement within one Dragonfly group (`--switches`) | | |
| r72t213 image (ROCm 7.2.4) against r64 | r64 one-node profiles, 63B | GEMM 0.98, all-to-all 1.02: no change; env_validate 23.5 against about 23 TFLOP/s per GCD |
| `PYTORCH_ROCM_ARCH=gfx90a` for JIT builds | 796 s fused-kernel compile | 123 s first build, 9 s cached |
| Fused RoPE (`XMOE_FUSED_ROPE=1`), not LUMI-specific | 1.66 ms per tensor (MBS 1) | 0.41 ms, bit-identical; training A/B pending |

## 5. Budget used

| Tier | Planned GPU-hours | Used | Decision |
|---|---|---|---|
| 0 | ~100 | ~26 (r64: env_validate 1.1, 63B profiles 4.5, kernel and attention tests 0.4; r72t213: image checks and network probes 0.3, 63B profiles 5.9, 173B profiles 6.8, 16-node all-to-all benchmark 6.3). Complete | approved |
| 1 | ~500 | | |
| 2 | ~2–3k | | |
| 3 | ~6–10k | | |
