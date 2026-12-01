"""Correctness of the grouped-GEMM expert kernels against per-expert torch.matmul, forward and backward.

Covers experts that receive no tokens. The Primus-Turbo fork comments out the step that zeroes the weight
gradient of such experts (csrc/kernels/grouped_gemm/ck_grouped_gemm.cu) and allocates that gradient with
at::empty, so it may return whatever the allocator hands back. The test fills freed GPU memory with NaN
first, so stale memory shows up as a failure.

    lumi/xrun python tests/xmoe/test_grouped_gemm.py            # Triton kernel
    USE_AITER_GROUPGEMM=True lumi/xrun python tests/xmoe/test_grouped_gemm.py   # Triton and Primus-Turbo
"""
import os
import sys

import torch

# Shapes of one 173B MoE layer on one GCD: 256 experts / EP 8 = 32 local experts, hidden 7168, expert FFN 2048.
NUM_EXPERTS, NUM_RANKS, HIDDEN, FFN = 32, 8, 7168, 2048
TOKENS = 8192
REL_TOL = 2e-2  # bf16 inputs, fp32 accumulation, compared with an fp32 reference


def splits_with_empty_experts(num_tokens, num_chunks, num_empty, gen):
    """Random token counts per chunk; the first `num_empty` experts get no tokens from any rank."""
    weights = torch.rand(num_chunks, generator=gen)
    weights.view(NUM_RANKS, NUM_EXPERTS)[:, :num_empty] = 0
    counts = (weights / weights.sum() * num_tokens).floor().long()
    counts[weights.argmax()] += num_tokens - counts.sum()
    return counts


def poison_free_memory():
    """Fill memory the caching allocator will hand out next with NaN."""
    free, _ = torch.cuda.mem_get_info()
    junk = torch.full((int(free * 0.5) // 2,), float("nan"), dtype=torch.bfloat16, device="cuda")
    del junk


def rel_err(x, ref):
    return ((x.float() - ref).norm() / ref.norm().clamp_min(1e-12)).item()


def check(name, out, ref):
    err = rel_err(out, ref)
    ok = torch.isfinite(out).all().item() and err < REL_TOL
    print(f"  [{'ok' if ok else 'FAIL'}] {name:<34} rel err {err:.2e}")
    return ok


def test_triton(num_empty=4):
    from deepspeed.moe.triton_groupgemm import Kernel4v2_GEMM, build_index_tensors

    gen = torch.Generator().manual_seed(0)
    splits = splits_with_empty_experts(TOKENS, NUM_RANKS * NUM_EXPERTS, num_empty, gen).cuda()
    x = (torch.randn(TOKENS, HIDDEN, device="cuda") * 0.1).bfloat16().requires_grad_()
    w = (torch.randn(NUM_EXPERTS, FFN, HIDDEN, device="cuda") * 0.02).bfloat16().requires_grad_()
    dy = torch.randn(TOKENS, FFN, device="cuda").bfloat16()

    idx, starts, sizes = build_index_tensors(splits, NUM_EXPERTS)
    poison_free_memory()
    y = Kernel4v2_GEMM.apply(x, w, idx, starts, sizes)
    y.backward(dy)

    # Inputs are rank-major chunks [r0e0, r0e1, ..., r1e0, ...]; chunk j belongs to expert j % NUM_EXPERTS.
    xr, wr = x.detach().float().requires_grad_(), w.detach().float().requires_grad_()
    chunks = torch.split(xr, splits.tolist())
    yr = torch.cat([c @ wr[j % NUM_EXPERTS].T for j, c in enumerate(chunks)])
    yr.backward(dy.float())

    print(f"Triton grouped GEMM ({num_empty} of {NUM_EXPERTS} experts without tokens)")
    ok = check("forward", y, yr)
    ok &= check("grad input", x.grad, xr.grad)
    ok &= check("grad weight", w.grad, wr.grad)
    ok &= check("grad weight, empty experts = 0", w.grad[:num_empty], wr.grad[:num_empty]) if num_empty else True
    return ok


def test_primus(num_empty=4):
    import primus_turbo.pytorch as turbo

    gen = torch.Generator().manual_seed(0)
    group_lens = splits_with_empty_experts(TOKENS, NUM_EXPERTS * NUM_RANKS, num_empty, gen)
    group_lens = group_lens.view(NUM_RANKS, NUM_EXPERTS).sum(0).cuda()   # expert-contiguous, as FusedExperts_Primus
    a = (torch.randn(TOKENS, HIDDEN, device="cuda") * 0.1).bfloat16().requires_grad_()
    b = (torch.randn(NUM_EXPERTS, HIDDEN, FFN, device="cuda") * 0.02).bfloat16().requires_grad_()
    dy = torch.randn(TOKENS, FFN, device="cuda").bfloat16()

    poison_free_memory()
    y = turbo.ops.grouped_gemm(a, b, group_lens, trans_b=False)
    y.backward(dy)

    ar, br = a.detach().float().requires_grad_(), b.detach().float().requires_grad_()
    yr = torch.cat([c @ br[g] for g, c in enumerate(torch.split(ar, group_lens.tolist()))])
    yr.backward(dy.float())

    print(f"Primus-Turbo grouped GEMM ({num_empty} of {NUM_EXPERTS} experts without tokens)")
    ok = check("forward", y, yr)
    ok &= check("grad input", a.grad, ar.grad)
    ok &= check("grad weight, experts with tokens", b.grad[num_empty:], br.grad[num_empty:])
    if num_empty:
        empty = b.grad[:num_empty]
        zero = bool((empty == 0).all())
        print(f"  [{'ok' if zero else 'FAIL'}] {'grad weight, empty experts = 0':<34} "
              f"max |grad| {empty.float().abs().nan_to_num(float('inf')).max().item():.3g}")
        ok &= zero
    return ok


if __name__ == "__main__":
    print(f"{torch.cuda.get_device_name(0)}  torch {torch.__version__}  hip {torch.version.hip}")
    results = [test_triton(0), test_triton(4)]
    if os.environ.get("USE_AITER_GROUPGEMM") == "True":
        results += [test_primus(0), test_primus(4)]
    sys.exit(0 if all(results) else 1)
