#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""诊断：vLLM 的 unquantized linear 在 M=1 / M=2 时的真实耗时。

背景
----
E08 在裸 rocBLAS（`F.linear`）上测到：M=1 只有 56% of peak，M=2 直接 100%。
于是做了 pad patch（M=1 -> M=2），但端到端压测完全没提升（9.08 vs 9.4）。

怀疑点：vLLM 的 linear 不走 `torch.nn.functional.linear`，而是
`dispatch_unquantized_gemm()(layer, x, weight, bias)`，它有自己的 shape 判断，
pad 到 2 行未必能让它切到快分支。

这个脚本直接对比三条路径在同一 shape 上的表现：

    1. vLLM 的 UnquantizedLinearMethod.apply
    2. torch.nn.functional.linear
    3. torch.matmul(x, W.t())

不加载模型 —— 只构造一个 (34816, 5120) 的随机权重，十秒出结果。

用法
----
    python tools/probe_dispatch.py
    python tools/probe_dispatch.py --n 5120 --k 17408    # 换 down_proj 的 shape
"""

import argparse
import sys

import torch

PEAK_GBS = 1246.0


class FakeLayer(torch.nn.Module):
    """vLLM 的 apply 只用到 layer.weight，用最小包装即可。"""

    def __init__(self, w):
        super().__init__()
        self.weight = torch.nn.Parameter(w)


def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def report(tag, M, t, bytes_read):
    gbs = bytes_read / (t * 1e-3) / 1e9
    print(f"  M={M:<3} {t:>8.3f} ms {gbs:>8.0f} GB/s {gbs / PEAK_GBS * 100:>7.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=34816, help="输出维度（默认 gate_up）")
    ap.add_argument("--k", type=int, default=5120, help="输入维度（默认 gate_up）")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("需要 GPU")

    N, K = args.n, args.k
    bytes_read = N * K * 2
    print(f"shape: N={N}, K={K}, 权重 {bytes_read / 2**20:.0f} MiB")
    print(f"理论下限: {bytes_read / PEAK_GBS / 1e9 * 1e3:.3f} ms @ {PEAK_GBS:.0f} GB/s\n")

    W = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.05
    layer = FakeLayer(W)

    # ---------- 1. vLLM 路径 ----------
    print("=== vLLM UnquantizedLinearMethod.apply ===")
    from vllm.model_executor.layers import linear as vlinear

    try:
        impl = vlinear.dispatch_unquantized_gemm()
        print(f"  dispatch_unquantized_gemm() -> {impl}")
    except Exception as ex:
        print(f"  dispatch 查询失败: {str(ex)[:80]}")

    method = vlinear.UnquantizedLinearMethod()
    for M in (1, 2, 4):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        try:
            t = bench(lambda: method.apply(layer, x, None), args.iters)
            report("vllm", M, t, bytes_read)
        except Exception as ex:
            print(f"  M={M} 失败: {str(ex)[:90]}")

    # ---------- 2. 裸 F.linear ----------
    print("\n=== torch.nn.functional.linear ===")
    for M in (1, 2, 4):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        t = bench(lambda: torch.nn.functional.linear(x, W), args.iters)
        report("flinear", M, t, bytes_read)

    # ---------- 3. matmul ----------
    print("\n=== torch.matmul(x, W.t()) ===")
    for M in (1, 2, 4):
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        t = bench(lambda: torch.matmul(x, W.t()), args.iters)
        report("matmul", M, t, bytes_read)

    print("\n判读：")
    print("  若 vLLM 的 M=2 也接近理论下限 -> pad 思路对，问题在 patch 被 compile 绕过")
    print("  若 vLLM 的 M=1/M=2 一样慢     -> dispatch 有独立逻辑，pad 这条路走不通")


if __name__ == "__main__":
    main()
