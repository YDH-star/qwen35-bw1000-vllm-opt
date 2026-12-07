#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone GEMV benchmark：rocBLAS vs 手写 Triton，随机权重。

为什么单独跑
------------
在 vLLM 里验证一次要加载 50 GiB 权重（16 分钟）。用随机权重测同一个 shape，
一轮只要几秒，可以快速扫 BLOCK_N / BLOCK_K / num_warps / split-K。

两个靶子（来自 E07 的字节统计）
-------------------------------
* gate_up : N=34816, K=5120  -> N 方向能切出 272 个 workgroup，80 CU 够分
* down    : N=5120,  K=17408 -> 只有 40 个 workgroup，必须 split-K

用法
----
    python kernels/gemv_bench.py                      # 两个 shape 都测
    python kernels/gemv_bench.py --shape down         # 只测一个
    python kernels/gemv_bench.py --scan-m             # 额外跑 rocBLAS 的 M 扫描

判定标准：% of peak 的分母用实测单向带宽 1246 GB/s（见 tools/check_env.py），
不用标称 1600。

除 rocBLAS / Triton 之外，还测了 **pad M 到 2 或 4** 的做法：把输入复制成多行
喂给 rocBLAS，算完只取第一行。目的是绕开 rocBLAS 在 M=1 时的低效 GEMV 分支。
"""

import argparse
import itertools
import sys

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    sys.exit("未安装 triton")

PEAK_GBS = 1246.0

# E07 普查出的全部 M=1 GEMM。gate_up 已经优化完（100%），down 已 94.9%，
# 剩下四个是今天要探的：它们和 gate_up 一样都是 M=1，可能也踩着同一条慢分支。
SHAPES = {
    "gate_up": (34816, 5120),    # 44.5% 字节，已优化到 100%
    "down": (5120, 17408),       # 22.3%，rocBLAS 94.9%
    "in_proj": (16384, 5120),    # 15.7%，线性注意力 q+k+v+z
    "o_proj": (5120, 6144),      #  7.9%，输出投影
    "lm_head": (248320, 5120),   #  5.0%，词表 248320
    "qkv": (14336, 5120),        #  4.6%，全注意力（q 带 gate）
}


# ---------------------------------------------------------------- kernels
@triton.jit
def gemv_sum_kernel(
    x_ptr, w_ptr, y_ptr,
    N, K,
    stride_wn, stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """M=1 的 GEMV：每个 program 负责 BLOCK_N 个输出，沿 K 累加。

    用 tl.sum 做块内归约，不使用 tensor core —— M=1 时算力完全闲置，
    瓶颈只有权重读取，所以不需要 tl.dot。
    """
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    tl.store(y_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def gemv_splitk_kernel(
    x_ptr, w_ptr, y_ptr,
    N, K,
    stride_wn, stride_wk,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """split-K 版本：grid 的第二维把 K 切成若干段，各自累加后 atomic 合并。

    down_proj（N=5120）只有 40 个 N-tile，80 CU 吃不满，需要这个版本。
    y_ptr 必须是 fp32 且预先清零。
    """
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    nsplit = tl.num_programs(1)

    k_per = tl.cdiv(K, nsplit)
    k_begin = pid_k * k_per
    k_end = tl.minimum(k_begin + k_per, K)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(k_begin, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        x = tl.load(x_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)

    tl.atomic_add(y_ptr + offs_n, acc, mask=mask_n)


# ---------------------------------------------------------------- bench
def bench(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters  # ms


def run_pad(W, x, xpad):
    """把 M=1 的输入复制到 xpad（M 行），走 rocBLAS 的 GEMM 分支，只取第一行。

    rocBLAS 在 M=1 时会选一条专门的 GEMV 分支，带宽只有峰值的一半左右；
    M>=2 切回 GEMM 分支后直接拉满。这里把重复行喂进去，算完丢掉第二行。
    代价是多算一份结果（算力本来闲置），收益是访存效率翻倍。
    """
    xpad[0:1].copy_(x)
    out = torch.nn.functional.linear(xpad, W)
    return out[0:1]


def run_triton_sum(W, x, y, block_n, block_k, num_warps):
    N, K = W.shape
    grid = (triton.cdiv(N, block_n),)
    gemv_sum_kernel[grid](
        x, W, y, N, K, W.stride(0), W.stride(1),
        BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps,
    )
    return y


def run_triton_splitk(W, x, y32, block_n, block_k, num_warps, split_k):
    N, K = W.shape
    y32.zero_()
    grid = (triton.cdiv(N, block_n), split_k)
    gemv_splitk_kernel[grid](
        x, W, y32, N, K, W.stride(0), W.stride(1),
        BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps,
    )
    return y32.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="all", choices=["all", *SHAPES])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--scan-m", action="store_true", help="额外跑 rocBLAS 的 M 扫描")
    ap.add_argument("--quick", action="store_true",
                    help="只测 rocBLAS 的 M=1/2/4，跳过 Triton 扫描（几秒出结果）")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit("需要 GPU")

    targets = SHAPES.items() if args.shape == "all" else [(args.shape, SHAPES[args.shape])]

    for name, (N, K) in targets:
        print("=" * 92)
        print(f"{name}: N={N}, K={K}, 权重 {N * K * 2 / 2**20:.0f} MiB")
        print("=" * 92)

        torch.manual_seed(0)
        W = (torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.05)
        x = torch.randn(1, K, dtype=torch.bfloat16, device="cuda")
        bytes_read = N * K * 2

        if args.quick:
            # 只关心一件事：pad 到 M=2 能不能把带宽拉起来
            print(f"{'M':>4}{'耗时(ms)':>12}{'带宽(GB/s)':>14}{'% of peak':>12}")
            print('-' * 44)
            res = {}
            for M in (1, 2, 4):
                xq = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
                tt = bench(lambda: torch.nn.functional.linear(xq, W), args.iters)
                gbs = bytes_read / (tt / 1e3) / 1e9
                res[M] = gbs
                print(f"{M:>4}{tt:>12.3f}{gbs:>14.0f}{gbs / PEAK_GBS * 100:>11.1f}%")
                del xq
            print(f"\n判定: M=1 {res[1]:.0f} GB/s -> M=2 {res[2]:.0f} GB/s，"
                  f"{'值得 pad' if res[2] / res[1] > 1.3 else '不值得'}"
                  f"（{res[2] / res[1]:.2f}x）\n")
            del W
            torch.cuda.empty_cache()
            continue

        ref = torch.nn.functional.linear(x, W)
        y_buf = torch.empty(1, N, dtype=torch.bfloat16, device="cuda")
        y32_buf = torch.zeros(1, N, dtype=torch.float32, device="cuda")

        t_ideal = bytes_read / PEAK_GBS / 1e9 * 1e3
        print(f"理论上限（只算读权重）: {t_ideal:.3f} ms @ {PEAK_GBS:.0f} GB/s\n")

        rows = []

        # --- rocBLAS baseline ---
        t = bench(lambda: torch.nn.functional.linear(x, W), args.iters)
        rows.append(("rocBLAS", "F.linear M=1", t, None))

        # --- pad M 到 2 / 4：绕开 M=1 的 GEMV 分支 ---
        for pad_to in (2, 4):
            xpad = torch.empty(pad_to, K, dtype=torch.bfloat16, device="cuda")
            if pad_to > 1:
                xpad[1:].zero_()
            run_pad(W, x, xpad)
            err = (run_pad(W, x, xpad).float() - ref.float()).abs().max().item()
            t = bench(lambda: run_pad(W, x, xpad), args.iters)
            rows.append((f"rocBLAS+pad{pad_to}", f"F.linear M={pad_to}", t, err))

        # --- Triton 扫描 ---
        best = None
        for bn, bk, nw in itertools.product((64, 128, 256), (128, 256, 512), (4, 8)):
            if bk > K:
                continue
            try:
                run_triton_sum(W, x, y_buf, bn, bk, nw)
                err = (y_buf.float() - ref.float()).abs().max().item()
                t = bench(lambda: run_triton_sum(W, x, y_buf, bn, bk, nw), args.iters)
            except Exception as e:
                print(f"  ! BN={bn} BK={bk} w={nw} 失败: {str(e)[:60]}")
                continue
            cfg = f"BN={bn} BK={bk} w={nw}"
            rows.append(("Triton-sum", cfg, t, err))
            if err > 1.0:
                print(f"  ! {cfg} 误差偏大 {err:.3f}，结果可能不可信")
            if best is None or t < best[0]:
                best = (t, cfg, err)

        # --- split-K（仅当 N-tile 数不足以喂满 80 CU 时才有意义）---
        n_tiles = triton.cdiv(N, 128)
        if n_tiles < 80:
            for sk in (2, 4, 8):
                try:
                    run_triton_splitk(W, x, y32_buf, 128, 256, 4, sk)
                    err = (y32_buf.float() - ref.float()).abs().max().item()
                    t = bench(lambda: run_triton_splitk(W, x, y32_buf, 128, 256, 4, sk), args.iters)
                except Exception as e:
                    print(f"  ! split-K={sk} 失败: {str(e)[:60]}")
                    continue
                cfg = f"BN=128 BK=256 w=4 sk={sk}"
                rows.append(("Triton-splitK", cfg, t, err))
                if best is None or t < best[0]:
                    best = (t, cfg, err)

        # --- 输出 ---
        print(f"\n{'方法':<14}{'配置':<24}{'耗时(ms)':>10}{'带宽(GB/s)':>12}"
              f"{'% of peak':>11}{'最大误差':>10}")
        print("-" * 92)
        rows.sort(key=lambda r: r[2])
        for method, cfg, t, err in rows:
            gbs = bytes_read / (t * 1e-3) / 1e9
            err_s = "-" if err is None else f"{err:.4f}"
            print(f"{method:<14}{cfg:<24}{t:>10.3f}{gbs:>12.0f}"
                  f"{gbs / PEAK_GBS * 100:>10.1f}%{err_s:>10}")

        base = [r for r in rows if r[0] == "rocBLAS"][0][2]
        if best:
            print(f"\n最佳 Triton: {best[1]}  {best[0]:.3f} ms  "
                  f"相对 rocBLAS {(base / best[0] - 1) * 100:+.1f}%")

        # --- M 扫描（只测 rocBLAS，看 tile 效率随 M 的变化）---
        if args.scan_m:
            print(f"\n--- M 扫描（rocBLAS，看 tile 利用率怎么随 M 变）---")
            print(f"{'M':>4}{'耗时(ms)':>12}{'每 token(ms)':>14}{'带宽(GB/s)':>12}{'% of peak':>11}")
            for M in (1, 2, 4, 8, 16, 32, 64):
                xm = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
                t = bench(lambda: torch.nn.functional.linear(xm, W), args.iters)
                gbs = bytes_read / (t * 1e-3) / 1e9
                print(f"{M:>4}{t:>12.3f}{t / M:>14.3f}{gbs:>12.0f}{gbs / PEAK_GBS * 100:>10.1f}%")

        print()


if __name__ == "__main__":
    main()
