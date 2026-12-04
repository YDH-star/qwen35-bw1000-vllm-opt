#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 gate_up 的 M=1 GEMV 调用 pad 成 M=2，绕开 rocBLAS 的慢路径。

背景（见 experiments.md E08 / E09）
-----------------------------------
rocBLAS 在 M=1 时选一条专门的 GEMV 分支，`gate_up`（34816×5120）上只跑到
56% of peak；M=2 就切回 GEMM 分支，直接到 100%。实测：

    M=1   0.510 ms   56.1%
    M=2   0.286 ms  100.1%   ← 等于理论下限
    Triton 手写       0.308 ms   93.0%

所以最优解不是写 kernel，是把输入复制成 2 行喂进去，算完丢掉第二行。

当前状态：端到端压测没有提升（9.08 vs 9.4），正在查原因。本版加入了诊断输出：

    [pad] 新 shape (34816, 5120) x=(1, 5120) dim=2     ← 权重和输入都符合预期
    [pad] gate_up call#1: x=(1, 5120) dtype=torch.bfloat16
    [pad] 累计命中 500

如果只看到「已挂载」而没有「新 shape」，说明这个 shape 压根没出现过 ——
真实模型的 gate_up 权重形状和 `(34816, 5120)` 不同。

用法
----
必须在 vLLM 引擎初始化之前 import，见 `scripts/serve_patched.py`。
"""

import time

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

# merged gate_up 的权重形状。想扩展到别的层时往这里加，但先确认那一层
# 的 rocBLAS 也是低效的（down_proj 就不是，它已经 94.9%）。
TARGET = (34816, 5120)

# 前这么多次调用里记录所有出现过的权重 shape（约 15 个 token），之后零开销
PROBE_CALLS = 1000

_orig_apply = UnquantizedLinearMethod.apply
_stats = {"calls": 0, "hit": 0, "gate_calls": 0, "m_not1": 0}
_seen = {}


def _timing_probe(self, layer, x, bias):
    """在真实调用现场对比 M=1 与 M=2 的耗时，并打印张量的内存特征。

    目的：bench 里 M=2 能到 100% of peak，真实链路里却没有收益。
    怀疑是内存布局差异 —— 打印 stride 和地址对齐就能看出来。
    """
    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _orig_apply(self, layer, x, bias)
        torch.cuda.synchronize()
        t_m1 = (time.perf_counter() - t0) / 20 * 1e3

        x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
        x2[0:1].copy_(x)
        x2[1:].zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _orig_apply(self, layer, x2, bias)
        torch.cuda.synchronize()
        t_m2 = (time.perf_counter() - t0) / 20 * 1e3

        print(
            f"[pad-timing] M=1 {t_m1:.3f} ms | M=2 {t_m2:.3f} ms | "
            f"x={tuple(x.shape)} stride={tuple(x.stride())} "
            f"align256={x.data_ptr() % 256 == 0} contig={x.is_contiguous()}",
            flush=True,
        )
    except Exception as ex:
        print(f"[pad-timing] 采样失败: {str(ex)[:100]}", flush=True)


def _patched_apply(self, layer, x, bias=None):
    _stats["calls"] += 1
    w = layer.weight

    # ---- 诊断：前 1000 次调用，记录遇到的所有权重 shape ----
    if _stats["calls"] <= PROBE_CALLS:
        key = (int(w.shape[0]), int(w.shape[1]))
        if key not in _seen:
            _seen[key] = 0
            if len(_seen) <= 12:
                print(
                    f"[pad] 新 shape {key}  x={tuple(x.shape)} dim={x.dim()}",
                    flush=True,
                )
        _seen[key] += 1

    if w.shape[0] == TARGET[0] and w.shape[1] == TARGET[1]:
        _stats["gate_calls"] += 1
        n = _stats["gate_calls"]
        if n <= 5:
            print(
                f"[pad] gate_up call#{n}: x={tuple(x.shape)} dim={x.dim()} "
                f"dtype={x.dtype}",
                flush=True,
            )

        if x.dim() == 2 and x.shape[0] == 1:
            x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
            x2[0:1].copy_(x)
            x2[1:].zero_()
            out = _orig_apply(self, layer, x2, bias)

            _stats["hit"] += 1
            if _stats["hit"] % 500 == 0:
                print(f"[pad] 累计命中 {_stats['hit']}", flush=True)
            if _stats["hit"] % 2000 == 0:
                _timing_probe(self, layer, x, bias)
            return out[0:1]

        _stats["m_not1"] += 1
        if _stats["m_not1"] <= 3:
            print(
                f"[pad] gate_up 命中但形状不符: x={tuple(x.shape)} dim={x.dim()}",
                flush=True,
            )

    return _orig_apply(self, layer, x, bias)


UnquantizedLinearMethod.apply = _patched_apply
print(
    f"[pad] 已挂载：M=1 且 shape={TARGET} 的 linear 调用会 pad 到 2 行\n"
    f"[pad] 诊断开启：前 {PROBE_CALLS} 次调用会打印遇到的权重 shape",
    flush=True,
)
