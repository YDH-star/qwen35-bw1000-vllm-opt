#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 gate_up 的 M=1 GEMV 调用 pad 成 M=2，绕开 rocBLAS 的慢路径。

背景（见 experiments.md E08）
------------------------------
rocBLAS 在 M=1 时选一条专门的 GEMV 分支，`gate_up`（34816×5120）上只跑到
56% of peak；M=2 就切回 GEMM 分支，直接到 100%。实测：

    M=1   0.510 ms   56.1%
    M=2   0.286 ms  100.1%   ← 等于理论下限
    Triton 手写       0.308 ms   93.0%

所以最优解不是写 kernel，是把输入复制成 2 行喂进去，算完丢掉第二行。
代价是多算一行的结果（decode 时算力本来闲置），收益是访存效率翻一倍。

安全性
------
* 只在 `x.dim() == 2 and x.shape[0] == 1` 时触发 —— prefill（M>1）和 batch>1 都不碰
* 只匹配 `(34816, 5120)` 这一个 shape —— 其他层不动
* 返回 view（`out[0:1]`），不产生额外拷贝

用法
----
必须在 vLLM 引擎初始化之前 import，见 `scripts/serve_patched.py`。
"""

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

# merged gate_up 的权重形状。想扩展到别的层时往这里加，但先确认那一层
# 的 rocBLAS 也是低效的（down_proj 就不是，它已经 94.9%）。
TARGET = (34816, 5120)

_orig_apply = UnquantizedLinearMethod.apply
_stats = {"hit": 0, "miss": 0}


def _patched_apply(self, layer, x, bias=None):
    if x.dim() == 2 and x.shape[0] == 1:
        w = layer.weight
        if w.shape[0] == TARGET[0] and w.shape[1] == TARGET[1]:
            x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
            x2[0:1].copy_(x)
            x2[1:].zero_()
            out = _orig_apply(self, layer, x2, bias)

            _stats["hit"] += 1
            if _stats["hit"] == 1:
                print(
                    f"[pad] 命中 gate_up {tuple(w.shape)}：M=1 -> M=2，"
                    f"后续每次 decode 都走这条路",
                    flush=True,
                )
            return out[0:1]
    _stats["miss"] += 1
    return _orig_apply(self, layer, x, bias)


UnquantizedLinearMethod.apply = _patched_apply
print(
    f"[pad] 已挂载：M=1 且 shape={TARGET} 的 linear 调用会 pad 到 2 行",
    flush=True,
)
