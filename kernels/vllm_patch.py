#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gate_up（34816×5120）在 decode 阶段的加速补丁。

背景（见 experiments.md E07 / E08 / E09）
-----------------------------------------
这一层占 44.5% 的权重字节，M=1 时 rocBLAS 只有 56% of peak。两条路试过：

    pad 到 M=2      bench 100%  端到端无效（E09）—— 库在真实链路里不买账
    Triton 自写     bench 93%   待验证（E10）

pad 失败的原因：库对 "M=2" 的判断不只看行数，还看 stride、对齐、张量来源。
既然猜不透启发式，就自己接管这一层的 kernel。

三种后端，用环境变量 `GATEUP_BACKEND` 切换
-------------------------------------------
    pad      输入复制成 2 行（默认，实测 0.285 ms）
    triton   用自己的 kernel 接管（0.308 ms，备选）
    off      原样调用，不干预（对照用）

现场计时用 `GATEUP_PROBE=1` 打开，默认关闭 —— 它内部有 cuda.synchronize()，
会打断图执行的流水，压测时不能开。

用法
----
必须在 vLLM 引擎初始化之前 import，见 `scripts/serve_patched.py`：

    GATEUP_BACKEND=triton python scripts/serve_patched.py serve ...
"""

import os
import time

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

from typing import Optional

from torch.library import custom_op

from vllm.model_executor.layers.linear import UnquantizedLinearMethod


# ------------------------------------------------------------------ custom op
# 为什么必须是 custom_op（而不是普通 Python 函数）：
# vLLM 的 compilation_config 里有 `dynamic_shapes_config.evaluate_guards=False`，
# 意味着 Dynamo 编译一次后不再检查 shape 假设。普通 Python 分支
# `if x.shape[0] == 1` 会在编译期被固化成常量 —— 而编译期喂的是 prefill 尺寸的
# 假输入，于是永远判成 False，之后 decode 真的 M=1 也不重编译（12-05 实测）。
#
# custom_op 对 Dynamo 是黑盒：整块作为一个 node 进图，内部 Python 在运行时求值。
# CUDA Graph 按 capture_sizes 分别捕获，M=1 那一份会录到 pad 路径。
@custom_op("qwen35::pad_gemv", mutates_args=())
def _pad_gemv_op(
    x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    if x.shape[0] != 1:
        # prefill / 多并发：本来就走快路径，不干预
        return torch.nn.functional.linear(x, w, bias)
    x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
    x2[0:1].copy_(x)
    x2[1:].zero_()
    return torch.nn.functional.linear(x2, w, bias)[0:1]


@_pad_gemv_op.register_fake
def _pad_gemv_fake(x, w, bias):
    return x.new_empty((x.shape[0], w.shape[0]))


# 需要 pad 的层。判定依据：M=1 与 M=2 的带宽差 > 1.5 倍（gemv_bench --quick 实测）
#
#   gate_up  34816x5120   57.5% -> 104.4%  (1.82x)  44.5% 字节
#   in_proj  16384x5120   56.3% -> 100.7%  (1.79x)  15.7%
#   qkv      14336x5120   50.4% -> 100.6%  (2.00x)   4.6%
#
# 不在列的：
#   down     5120x17408   95.0% -> 95.7%   本来就是快路径
#   o_proj   5120x6144    99.4% -> 99.3%   同上
#   lm_head  248320x5120 107.5% -> 107.2%  已经超过实测峰值
TARGETS = (
    (34816, 5120),   # gate_up
    (16384, 5120),   # in_proj（线性注意力 q+k+v+z）
    (14336, 5120),   # qkv（全注意力，q 带 gate）
)

BACKEND = os.environ.get("GATEUP_BACKEND", "pad").strip().lower()
# 计时采样默认关闭：它内部有 cuda.synchronize()，会打断图执行的流水。
# 只在需要现场取数时用 GATEUP_PROBE=1 打开。
PROBE = os.environ.get("GATEUP_PROBE", "0").strip() == "1"

# gemv_bench 扫出来的最佳配置（gate_up，93.0% of peak）
BLOCK_N = 64
BLOCK_K = 512
NUM_WARPS = 4

# 前这么多次调用记录出现过的权重 shape（约 15 个 token），之后零开销
PROBE_CALLS = 1000

_orig_apply = UnquantizedLinearMethod.apply
_stats = {"calls": 0, "hit": 0, "gate_calls": 0, "m_not1": 0}
_seen = {}


# ------------------------------------------------------------------ kernel
if HAS_TRITON:

    @triton.jit
    def _gemv_sum_kernel(
        x_ptr, w_ptr, y_ptr,
        N, K,
        stride_wn, stride_wk,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """M=1 的 GEMV：每个 program 负责 BLOCK_N 个输出，沿 K 累加。

        M=1 时 tensor core 完全闲置，瓶颈只有权重读取，所以不用 tl.dot，
        直接把权重读进来乘加，用 tl.sum 做块内归约。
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


def _triton_gemv(x, w):
    """用自写 kernel 算 x @ w.T，x 为 (1, K)。"""
    N, K = w.shape
    x = x.contiguous()
    y = torch.empty(1, N, dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(N, BLOCK_N),)
    _gemv_sum_kernel[grid](
        x, w, y,
        N, K,
        w.stride(0), w.stride(1),
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=NUM_WARPS,
    )
    return y


# ------------------------------------------------------------- diagnostics
def _timing_probe(self, layer, x, bias):
    """在真实调用现场对比三种实现的耗时。

    bench 里快的，线上未必快（E09 就栽在这里）。所以每次都在真实张量上量。
    """
    try:
        w = layer.weight

        def _time(fn, n=20):
            fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / n * 1e3

        t_base = _time(lambda: _orig_apply(self, layer, x, bias))

        x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
        x2[0:1].copy_(x)
        x2[1:].zero_()
        t_pad = _time(lambda: _orig_apply(self, layer, x2, bias))

        msg = (
            f"[probe] M=1 {t_base:.3f} ms | pad2 {t_pad:.3f} ms | "
            f"x={tuple(x.shape)} stride={tuple(x.stride())} "
            f"contig={x.is_contiguous()} align256={x.data_ptr() % 256 == 0}"
        )

        if HAS_TRITON:
            t_tri = _time(lambda: _triton_gemv(x, w))
            msg += f" | triton {t_tri:.3f} ms"

        print(msg, flush=True)
    except Exception as ex:
        print(f"[probe] 采样失败: {str(ex)[:120]}", flush=True)


# ------------------------------------------------------------------ patch
def _pad_and_apply(self, layer, x, bias):
    """把 (1, K) 复制成 (2, K)，算完取第一行。"""
    x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
    x2[0:1].copy_(x)
    x2[1:].zero_()
    return _orig_apply(self, layer, x2, bias)[0:1]


def _patched_apply(self, layer, x, bias=None):
    w = layer.weight
    # 用显式 or 而不是 `(shape) in TARGETS`：后者要构造 tuple 再查表，
    # 在 Dynamo 里未必能 fold 成静态常量。
    is_target = (
        (w.shape[0] == 34816 and w.shape[1] == 5120)
        or (w.shape[0] == 16384 and w.shape[1] == 5120)
        or (w.shape[0] == 14336 and w.shape[1] == 5120)
    )

    # ---- 编译 / 图捕获期：极简路径 ----
    # 这里绝不能出现 print、dict 修改、cuda.synchronize —— Dynamo 在 fullgraph 模式下
    # 遇到无法追踪的操作会直接抛 Unsupported，整个引擎起不来（12-05 就是这么崩的）。
    if torch.compiler.is_compiling():
        # 只判断权重 shape（静态，编译期可折叠），不判断输入 shape
        if is_target:
            return torch.ops.qwen35.pad_gemv(x, w, bias)
        return _orig_apply(self, layer, x, bias)

    # ---- eager 路径：可以诊断 ----
    _stats["calls"] += 1

    if _stats["calls"] <= PROBE_CALLS:
        key = (int(w.shape[0]), int(w.shape[1]))
        if key not in _seen:
            _seen[key] = 0
            if len(_seen) <= 12:
                print(f"[patch] 新 shape {key}  x={tuple(x.shape)} dim={x.dim()}", flush=True)
        _seen[key] += 1

    if is_target:
        _stats["gate_calls"] += 1
        if _stats["gate_calls"] <= 3:
            print(
                f"[patch] gate_up call#{_stats['gate_calls']}: x={tuple(x.shape)} "
                f"dim={x.dim()} dtype={x.dtype} backend={BACKEND}",
                flush=True,
            )

        if x.dim() == 2 and x.shape[0] == 1:
            _stats["hit"] += 1
            if PROBE and _stats["hit"] % 2000 == 0:
                _timing_probe(self, layer, x, bias)

            if BACKEND == "triton" and HAS_TRITON:
                return _triton_gemv(x, w)
            if BACKEND == "pad":
                return _pad_and_apply(self, layer, x, bias)
        else:
            _stats["m_not1"] += 1
            if _stats["m_not1"] <= 3:
                print(
                    f"[patch] gate_up 命中但形状不符: x={tuple(x.shape)} dim={x.dim()}",
                    flush=True,
                )

    return _orig_apply(self, layer, x, bias)


UnquantizedLinearMethod.apply = _patched_apply
print(
    f"[patch] 已挂载 backend={BACKEND} targets={len(TARGETS)}层 "
    f"triton={'可用' if HAS_TRITON else '不可用'} "
    f"cfg=BN{BLOCK_N}/BK{BLOCK_K}/w{NUM_WARPS} probe={'on' if PROBE else 'off'}",
    flush=True,
)
