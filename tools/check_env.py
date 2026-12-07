#!/usr/bin/env python3
"""环境自检 + 带宽实测。

用法: python tools/check_env.py

输出三部分:
  1. 版本与设备
  2. 显存带宽 microbench（后面所有 % of peak 的分母）
  3. Qwen3.5 相关算子探针
"""
import os
import time

import torch

BAR = "=" * 62


def sec(title):
    print(f"\n{BAR}\n{title}\n{BAR}")


def check_versions():
    sec("1. 版本与设备")
    print(f"python      : {os.sys.version.split()[0]}")
    print(f"torch       : {torch.__version__}")
    print(f"hip         : {getattr(torch.version, 'hip', 'n/a')}")
    try:
        import vllm
        print(f"vllm        : {vllm.__version__}")
    except Exception as e:
        print(f"vllm        : 不可用 ({e})")

    if not torch.cuda.is_available():
        print("! 设备不可用")
        return False

    print(f"device count: {torch.cuda.device_count()}")
    print(f"device name : {torch.cuda.get_device_name(0)}")
    prop = torch.cuda.get_device_properties(0)
    total_gib = prop.total_memory / 1024 ** 3
    print(f"total memory: {total_gib:.2f} GiB")
    return True


def bench_bandwidth():
    """copy 测双向带宽，read 测纯读带宽。取多次最好值。"""
    sec("2. 显存带宽实测")
    n_bytes = 512 * 1024 * 1024
    x = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)

    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        y.copy_(x)
    torch.cuda.synchronize()
    copy_gbs = 2 * n_bytes * iters / (time.perf_counter() - t0) / 1e9

    xf = x.view(torch.float32)
    torch.sum(xf)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.sum(xf)
    torch.cuda.synchronize()
    read_gbs = n_bytes * iters / (time.perf_counter() - t0) / 1e9

    print(f"copy 双向带宽 : {copy_gbs:.1f} GB/s   ← % of peak 的分母")
    print(f"read 单向带宽 : {read_gbs:.1f} GB/s   （sum 归约有开销，偏低，仅供参考）")
    print("理论值 BW1000 : 1600 GB/s (HBM2E 1.6 TB/s)")
    print(f"copy 达成率   : {copy_gbs / 1600 * 100:.1f}%")
    print("\n> % of peak 用【copy 双向带宽】做分母，不要用 1600，也不要用 read 单向。")
    print("> 依据：真实 GEMM 能跑到 1339 GB/s（lm_head 实测），read bench 的 1246 是")
    print("> torch.sum 的归约开销造成的低估。2026-12-07 修正，此前用 1246 导致百分比虚高约 8%。")
    return copy_gbs


def check_ops():
    sec("3. 算子探针")
    try:
        from vllm.model_executor.models.registry import ModelRegistry
        archs = ModelRegistry.get_supported_archs()
        qwen = sorted([a for a in archs if "qwen" in a.lower()])
        hit = [a for a in qwen if "Qwen3_5" in a or "Qwen3_6" in a]
        print(f"qwen 架构总数 : {len(qwen)}")
        print(f"Qwen3_5/3_6   : {hit if hit else '未命中'}")
    except Exception as e:
        print(f"registry 不可用 ({e})")

    for mod in ("flash_attn", "triton", "causal_conv1d"):
        try:
            m = __import__(mod)
            print(f"{mod:14s}: {getattr(m, '__version__', 'ok')}")
        except Exception:
            print(f"{mod:14s}: 缺失")


def kv_estimate(bw_gbs=None):
    """按实测带宽估算 decode 天花板，并核对 KV 容量。"""
    sec("4. Roofline 速算")
    params = 27e9
    w_gib = params * 2 / 1024 ** 3
    print(f"权重 BF16         : {w_gib:.1f} GiB")
    if bw_gbs:
        print(f"decode 天花板     : {bw_gbs * 1e9 / (params * 2):.1f} tok/s "
              f"(按实测 {bw_gbs:.0f} GB/s)")
    # KV: 16 层全注意力 x 4 KV heads x 256 dim x 2(K,V) x 2 bytes
    kv_per_tok = 16 * 2 * 4 * 256 * 2
    print(f"KV 每 token       : {kv_per_tok / 1024:.0f} KB")
    free = 65520 / 1024 * 0.92 - w_gib
    print(f"理论可放 KV       : {free * 1024 ** 3 / kv_per_tok / 1e4:.1f} 万 token"
          f"（假设 8.5 GiB 全给 KV）")


if __name__ == "__main__":
    ok = check_versions()
    bw = bench_bandwidth() if ok else None
    if ok:
        check_ops()
        kv_estimate(bw)
    print(f"\n{BAR}\n自检结束\n{BAR}")
