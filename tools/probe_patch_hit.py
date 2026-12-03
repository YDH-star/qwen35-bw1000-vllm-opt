#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证 pad patch 是否对真实的 vLLM 层生效 —— 不加载模型，十秒出结果。

背景
----
`tools/probe_dispatch.py` 已经证明：`UnquantizedLinearMethod.apply` 在 M=2 时
确实能到 101% of peak。但端到端压测没提升，怀疑 patch 没有被真正调用。

这个脚本构造一个和 gate_up 同 shape 的 `MergedColumnParallelLinear`，
走一次 forward，直接看 patch 的计数器。

可能的结论：

* `hit > 0` —— patch 对这类层有效，问题在别处（比如真实模型的层类型不同）
* `hit == 0` 且 `shape_other` 很大 —— 权重形状不是 `(34816, 5120)`（可能被切分了）
* `hit == 0` 且 `dim_not2` 很大 —— 输入不是 2 维（可能是 3 维 `[B, T, H]`）

用法
----
    python tools/probe_patch_hit.py
"""

import os
import sys

# 允许从任意目录执行：把项目根加入 sys.path，才能 import kernels.*
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def main():
    if not torch.cuda.is_available():
        sys.exit("需要 GPU")

    import kernels.vllm_patch as vp
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    print(f"patch 目标 shape: {vp.TARGET}")
    print(f"初始统计: {vp._stats}\n")

    torch.manual_seed(0)
    # disable_tp=True 跳过 TP 组初始化（否则要 init_distributed_environment）
    try:
        layer = MergedColumnParallelLinear(
            input_size=5120,
            output_sizes=[17408, 17408],   # gate + up 合并成 34816
            bias=False,
            disable_tp=True,
        )
    except TypeError:
        # 老版本没有 disable_tp，退回到手动初始化 TP
        from vllm.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        init_distributed_environment(world_size=1, rank=0, local_rank=0)
        initialize_model_parallel(tensor_model_parallel_size=1)
        layer = MergedColumnParallelLinear(
            input_size=5120,
            output_sizes=[17408, 17408],
            bias=False,
        )

    layer = layer.cuda().to(torch.bfloat16)
    print(f"层权重 shape: {tuple(layer.weight.shape)}")
    print(f"quant_method: {type(layer.quant_method).__name__}\n")

    for M in (1, 2):
        x = torch.randn(M, 5120, dtype=torch.bfloat16, device="cuda")
        try:
            y = layer(x)
            print(f"M={M}: 输出 {tuple(y.shape)}  统计 {vp._stats}")
        except Exception as ex:
            print(f"M={M} 失败: {str(ex)[:120]}")

    print("\n判读：")
    print("  hit 增长      -> patch 对这类层有效，去查真实模型为什么没走到")
    print("  shape_other   -> 权重形状不是 (34816, 5120)，条件写死了")
    print("  dim_not2      -> 输入不是 2 维，条件太严")


if __name__ == "__main__":
    main()
