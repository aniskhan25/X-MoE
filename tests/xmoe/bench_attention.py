"""Time the parts of Megatron's 'attn_gemm' timer (megatron/model/transformer.py:872-921) on one GCD.

The timer covers the rotary embedding, the [s b h d] -> [b s h d] copies and the flash-attention forward. The
planner profiles show this timer 1.33-1.37x slower on LUMI than on Frontier while the other GEMMs match, so this
splits it up. Shapes default to the 63B/173B attention (seq 4096, head dim 128, causal, bf16).

    lumi/xrun python tests/xmoe/bench_attention.py
"""
import os

import torch
from einops import rearrange
from flash_attn import flash_attn_func

SEQ, HEAD_DIM, WARMUP, REPS = 4096, 128, 5, 20


def rotary_freqs(dim, seq):
    """megatron/model/rotary_pos_embedding.py RotaryEmbedding.forward, copied to avoid importing megatron.model."""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, device="cuda").float() / dim))
    freqs = torch.outer(torch.arange(seq, device="cuda").float(), inv_freq)
    return torch.cat((freqs, freqs), dim=-1)[:, None, None, :]


def apply_rotary_pos_emb(t, freqs):
    """megatron/model/rotary_pos_embedding.py apply_rotary_pos_emb (with _rotate_half), unchanged."""
    rot_dim = freqs.shape[-1]
    t, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    x1, x2 = rearrange(t, "... (j d) -> ... j d", j=2).unbind(dim=-2)
    rotated = torch.cat((-x2, x1), dim=-1)
    t = (t * freqs.cos().to(t.dtype)) + (rotated * freqs.sin().to(t.dtype))
    return torch.cat((t, t_pass), dim=-1)


def timed(fn):
    for _ in range(WARMUP):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(REPS):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / REPS


def main():
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, flash_attn {__import__('flash_attn').__version__}, "
          f"FLASH_ATTENTION_TRITON_AMD_ENABLE={os.environ.get('FLASH_ATTENTION_TRITON_AMD_ENABLE')}")
    print(f"{'heads':>5} {'mbs':>3} | {'rotary':>8} {'to bshd':>8} {'flash fwd':>9} {'to sbh':>8} {'total':>8} ms"
          f" | flash TFLOP/s")
    for heads in (40, 56):
        rope = rotary_freqs(HEAD_DIM, SEQ)
        for mbs in (1, 2, 4, 8):
            q, k, v = (torch.randn(SEQ, mbs, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16) for _ in range(3))

            def rotary():
                return apply_rotary_pos_emb(q, rope), apply_rotary_pos_emb(k, rope)

            qr, kr = rotary()

            def to_bshd():
                return [rearrange(x, "s b ... -> b s ...").contiguous() for x in (qr, kr, v)]

            qb, kb, vb = to_bshd()

            def flash():
                return flash_attn_func(qb, kb, vb, causal=True)

            out = flash()

            def to_sbh():
                return rearrange(out, "b s h d -> s b (h d)").contiguous()

            t = [timed(f) for f in (rotary, to_bshd, flash, to_sbh)]
            flops = 4 * mbs * SEQ * SEQ * heads * HEAD_DIM / 2  # causal forward
            print(f"{heads:>5} {mbs:>3} | " + " ".join(f"{x:8.3f}" for x in t[:2]) + f" {t[2]:9.3f} {t[3]:8.3f}"
                  f" {sum(t):8.3f} | {flops / t[2] / 1e9:6.1f}")


def rotary_fused():
    """Megatron's eager rotary against apex's fused kernel (same [s b h d] / [s 1 1 d] layout), forward + backward."""
    from apex.transformer.functional import fused_apply_rotary_pos_emb

    print(f"\n{'heads':>5} {'mbs':>3} | rotary fwd+bwd ms: {'eager':>7} {'apex':>7} | max |diff| out, grad")
    rope = rotary_freqs(HEAD_DIM, SEQ)
    for heads in (40, 56):
        for mbs in (1, 2, 4, 8):
            x = torch.randn(SEQ, mbs, heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            g = torch.randn_like(x)
            res = {}
            for name, f in (("eager", apply_rotary_pos_emb), ("apex", fused_apply_rotary_pos_emb)):
                x.grad = None
                out = f(x, rope)
                out.backward(g)
                res[name] = (out.detach(), x.grad.clone())
                res[name + "_ms"] = timed(lambda: f(x, rope).backward(g))
            d_out = (res["eager"][0] - res["apex"][0]).abs().max().item()
            d_grad = (res["eager"][1] - res["apex"][1]).abs().max().item()
            print(f"{heads:>5} {mbs:>3} | {'':>18} {res['eager_ms']:7.3f} {res['apex_ms']:7.3f} | {d_out:.2e}, {d_grad:.2e}")
    # In training q and k are strided views of the fused QKV output; check the fused kernel on such a view.
    qkv = torch.randn(SEQ, 2, 40, 3 * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    q = qkv[..., :HEAD_DIM]
    diff = (apply_rotary_pos_emb(q, rope) - fused_apply_rotary_pos_emb(q, rope)).abs().max().item()
    print(f"strided view (as in training): max |diff| {diff:.2e}")


if __name__ == "__main__":
    main()
    if not os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE"):
        rotary_fused()
