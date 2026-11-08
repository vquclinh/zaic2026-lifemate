"""Is the flash-linear-attention (fla) kernel of the gated delta rule safe to train with on this GPU?

Without fla, transformers runs the linear-attention layers of Qwen3.5 with its reference PyTorch code ("falling back
to its reference PyTorch implementation ... much slower": more than ten times on an H100 for chunk_gated_delta_rule,
per transformers). This compares, on random inputs of the Qwen3.5-4B layer shapes, the output and the input
gradients of fla's chunk_gated_delta_rule with transformers' reference implementation, and exits 1 if they differ
(the notebook then removes fla and the trainer uses the reference code, slower but known to be right).

    python scripts/check_fla.py
"""
from __future__ import annotations

import sys


def rel_err(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / (b.float().abs().max() + 1e-6))


def main() -> int:
    import torch
    if not torch.cuda.is_available():
        print("no GPU: fla not checked")
        return 1
    sys.modules["fla"] = None  # the transformers module below binds its reference implementation
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen
    reference = qwen.torch_chunk_gated_delta_rule
    del sys.modules["fla"]
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fast

    torch.manual_seed(0)
    worst = 0.0
    for batch, length, heads, dk, dv, dtype in ((1, 777, 32, 128, 128, torch.bfloat16),
                                                 (1, 2304, 32, 128, 128, torch.bfloat16),
                                                 (2, 300, 8, 64, 64, torch.float32)):
        def inputs():
            q = torch.randn(batch, length, heads, dk, device="cuda", dtype=dtype)
            k = torch.randn(batch, length, heads, dk, device="cuda", dtype=dtype)
            v = torch.randn(batch, length, heads, dv, device="cuda", dtype=dtype)
            g = -torch.rand(batch, length, heads, device="cuda", dtype=torch.float32) * 0.5
            beta = torch.rand(batch, length, heads, device="cuda", dtype=dtype).clamp(0.05, 0.95)
            return [x.requires_grad_() for x in (q, k, v, g, beta)]

        a = inputs()
        b = [x.detach().clone().requires_grad_() for x in a]
        out_ref, _ = reference(*a[:3], g=a[3], beta=a[4], use_qk_l2norm_in_kernel=True)
        out_fast, _ = fast(*b[:3], g=b[3], beta=b[4], use_qk_l2norm_in_kernel=True)
        grad = torch.randn_like(out_ref.float())
        (out_ref.float() * grad).sum().backward()
        (out_fast.float() * grad).sum().backward()
        errs = {"out": rel_err(out_fast, out_ref)}
        errs.update({name: rel_err(y.grad, x.grad) for name, x, y in zip("qkvgb", a, b)})
        print(f"T={length} H={heads} {str(dtype).split('.')[-1]}: max relative error " +
              ", ".join(f"{k} {v:.2e}" for k, v in errs.items()), flush=True)
        worst = max(worst, *errs.values())
    tolerance = 0.05  # bfloat16 inputs; a wrong kernel gives errors of order 1
    print(f"worst {worst:.2e} (tolerance {tolerance}):", "fla OK" if worst < tolerance else "fla DIFFERS")
    return 0 if worst < tolerance else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 (any failure means: do not use fla)
        print(f"fla check failed: {type(e).__name__}: {e}")
        sys.exit(1)
