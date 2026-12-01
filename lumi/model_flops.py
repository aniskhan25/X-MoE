"""Model FLOPs per iteration of an X-MoE model, with the formula X-MoE logs (megatron/utils.py,
throughput_calculator), and the TFLOP/s and MFU an iteration time gives.

    python3 lumi/model_flops.py --model-size 1T --gbs 4096 --gpus 960 --iter-s 74.8
    python3 lumi/model_flops.py --model-size 1T --gbs 4096 --gpus 960 --tflops 47.4   # time from TFLOP/s

Use it to score other frameworks (Primus / Megatron Core) on the same formula, and to check the paper's numbers.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Megatron-DeepSpeed-X-MoE/examples_xmoe_4d/utils"))
from model_registry import MODEL_SPECS  # noqa: E402

PEAK_TFLOPS = 191.5          # dense BF16 peak of one MI250X GCD
VOCAB = 50304                # GPT-2's 50257, padded to a multiple of 128 by Megatron


def flops_per_iteration(m, gbs):
    """Returns (total, attention score part), both in FLOPs, as X-MoE's throughput_calculator counts them."""
    h, s, L, k, f = m["h"], m["s"], m["layers"], m["k"], m["ffn"]
    proj = 4 * h * h * s                      # Q, K, V, output projections (no GQA)
    attn = 2 * h * s * s                      # QK^T and AV over the full s x s matrix
    ffn = 2 * f * h * s * k                   # two expert GEMMs (GELU), top-k experts per token
    fwd_macs = gbs * (L * (proj + attn + ffn) + VOCAB * h * s)
    to_flops = 3 * 2                           # forward + 2x backward; 2 FLOPs per MAC; recompute not counted
    return fwd_macs * to_flops, gbs * L * attn * to_flops


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model-size", required=True, choices=[k for k in MODEL_SPECS if "_" not in k])
    p.add_argument("--gbs", type=int, required=True, help="global batch, in sequences")
    p.add_argument("--gpus", type=int, required=True, help="GCDs")
    t = p.add_mutually_exclusive_group(required=True)
    t.add_argument("--iter-s", type=float, help="iteration time, seconds")
    t.add_argument("--tflops", type=float, help="logged TFLOP/s per GPU (to get the implied iteration time)")
    a = p.parse_args()

    m = MODEL_SPECS[a.model_size]
    total, attn = flops_per_iteration(m, a.gbs)
    iter_s = a.iter_s if a.iter_s else total / (a.tflops * 1e12 * a.gpus)
    tflops = total / (iter_s * a.gpus * 1e12)
    print(f"{a.model_size}: {m['layers']} layers, h {m['h']}, {m['ep']} experts top-{m['k']}, expert FFN {m['ffn']}, seq {m['s']}")
    print(f"  FLOPs per iteration (GBS {a.gbs}):  {total:.4g}   ({total / (a.gbs * m['s']):.4g} per token)")
    print(f"  attention-score share:              {100 * attn / total:.1f} %  (counted over the full, not causal, matrix)")
    print(f"  iteration time:                     {iter_s:.2f} s on {a.gpus} GCDs")
    print(f"  TFLOP/s per GCD:                    {tflops:.2f}   total {tflops * a.gpus / 1e3:.2f} PFLOP/s")
    print(f"  MFU:                                {100 * tflops / PEAK_TFLOPS:.2f} %")
    print(f"  MFU, attention counted causal (/2): {100 * (total - attn / 2) / (iter_s * a.gpus * 1e12) / PEAK_TFLOPS:.2f} %")


if __name__ == "__main__":
    main()
