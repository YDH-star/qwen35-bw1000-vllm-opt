#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""探测 Qwen3.5-27B 在 prefill / decode 阶段所有 GEMM 的真实 (M, N, K)。

为什么需要这个脚本
------------------
hipprof 只给出 kernel 名（如 `Cijk_..._MT32x16x4_...`），不给矩阵维度。
写自定义 kernel 之前必须知道那 14.7% 对应的是 `[5120 -> 17408]` 的 down_proj，
还是 `[5120 -> 6144]` 的 q_proj —— 两者权重相差 3 倍，K 维展开和 split-K 策略
完全不同。

实现方式
--------
1. **强制单进程**：V1 默认把 engine core 放在子进程，主进程里的 hook 抓不到任何东西。
   进入脚本第一件事就是设 `VLLM_ENABLE_V1_MULTIPROCESSING=0`。
2. 用 eager 模式加载（图执行下 Python 层只跑第一次，hook 不到后续 step）
3. monkey-patch `F.linear` / `torch.mm` / `torch.matmul`，用 depth 标记避免嵌套重复计数
4. 跑若干轮 generate，记录每次调用的 (M, N, K)
5. 按 (N, K) 聚合、按权重体积排序输出

兜底方案：如果记录的调用次数明显偏少（说明 GEMM 走的是 C++ custom op、绕过了
Python 层），改用 rocBLAS 自己的 trace：

    ROCBLAS_LAYER=3 python tools/probe_gemm.py ... 2> logs/rocblas_trace.log

日志里每行形如 `rocblas_sgemm, m, n, k, ...`，直接从 m/n/k 三列统计即可。
代价是日志量大（每 token 约 300 次调用）。

用法
----
    # 先停掉在线服务，独占显存
    bash scripts/serve.sh stop
    python tools/probe_gemm.py --out logs/gemm_shapes.json

输出
----
终端表格 + JSON。M=1 的行就是 decode 的 GEMV，M 较大的行是 prefill 的 GEMM。
"""

import argparse
import collections
import json
import os
import sys

# 必须在 import vllm 之前：V1 默认把 engine core 放子进程，主进程 hook 抓不到
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

HIDDEN = 5120
INTER = 17408


def classify(n, k):
    """按 (N, K) 猜模块名。猜不出就返回 '-'，以实测数据为准。"""
    if k == HIDDEN:
        if n > 100000:
            return "lm_head"
        if n == 2 * INTER:
            return "gate_up_proj (merged)"
        if n == INTER:
            return "gate/up_proj"
        if n == 8192:
            return "qkv_proj (6144+1024+1024)"
        if n == 6144:
            return "q_proj (24x256) 或 out_proj"
        if n == 1024:
            return "k/v_proj (4x256)"
        if n == HIDDEN:
            return "o_proj / in_proj 类"
    if n == HIDDEN:
        if k == INTER:
            return "down_proj"
        if k == 6144:
            return "o_proj (6144->5120)"
    return "-"


def resolve_model(explicit):
    """依次尝试：显式参数 → 环境变量 → scripts/env.sh → 平台约定路径。

    脚本单独运行时不会继承 `source scripts/env.sh` 的结果，所以自己解析一遍，
    省掉"先 source 再跑"这个容易忘的步骤。
    """
    if explicit:
        return explicit, "--model"
    v = os.environ.get("MODEL_PATH")
    if v:
        return v, "环境变量 $MODEL_PATH"
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    envsh = os.path.join(here, "scripts", "env.sh")
    if os.path.isfile(envsh):
        with open(envsh, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith(("export MODEL_PATH=", "MODEL_PATH=")):
                    v = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if v:
                        return v, "scripts/env.sh"
    guess = "/root/private_data/SothisAI/model/Aihub/Qwen3.5-27B/main/Qwen3.5-27B"
    if os.path.isdir(guess):
        return guess, "平台约定路径"
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="模型路径；不给则依次尝试 $MODEL_PATH、scripts/env.sh、平台约定路径")
    ap.add_argument("--max-model-len", type=int, default=4096,
                    help="探测不需要大上下文，4096 足够（默认）")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default="logs/gemm_shapes.json")
    args = ap.parse_args()

    args.model, src = resolve_model(args.model)
    if not args.model:
        sys.exit("找不到模型路径：用 --model 指定，或先 source scripts/env.sh")
    if not os.path.isdir(args.model):
        sys.exit(f"模型路径不存在：{args.model}")
    print(f"[0/3] 模型路径（来源：{src}）\n      {args.model}")

    import torch
    import torch.nn.functional as F
    from vllm import LLM, SamplingParams

    print("[1/3] 加载模型（eager 模式）...")
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        enforce_eager=True,               # 必须：图执行会绕过 Python hook
        limit_mm_per_prompt={"image": 0, "video": 0},
        trust_remote_code=True,
    )
    print("      加载完成")

    rec = collections.Counter()
    depth = [0]

    def note(m, n, k):
        if m and n and k and m > 0 and n > 0 and k > 0:
            rec[(int(m), int(n), int(k))] += 1

    orig_linear, orig_mm, orig_matmul = F.linear, torch.mm, torch.matmul

    def linear_probe(inp, weight, bias=None):
        if depth[0] == 0:
            try:
                note(inp.numel() // inp.shape[-1], weight.shape[0], weight.shape[1])
            except Exception:
                pass
        depth[0] += 1
        try:
            return orig_linear(inp, weight, bias)
        finally:
            depth[0] -= 1

    def mm_probe(a, b, *a1, **kw):
        if depth[0] == 0:
            try:
                if a.dim() == 2 and b.dim() == 2:
                    note(a.shape[0], b.shape[1], a.shape[1])
            except Exception:
                pass
        depth[0] += 1
        try:
            return orig_mm(a, b, *a1, **kw)
        finally:
            depth[0] -= 1

    def matmul_probe(a, b, *a1, **kw):
        if depth[0] == 0:
            try:
                if a.dim() == 2 and b.dim() == 2:
                    note(a.shape[0], b.shape[1], a.shape[1])
            except Exception:
                pass
        depth[0] += 1
        try:
            return orig_matmul(a, b, *a1, **kw)
        finally:
            depth[0] -= 1

    F.linear = linear_probe
    torch.mm = mm_probe
    torch.matmul = matmul_probe

    print(f"[2/3] 跑 {args.rounds} 轮 generate ...")
    sp = SamplingParams(max_tokens=32, temperature=0)
    prompt = "Explain what a roofline model is in one paragraph."
    for i in range(args.rounds):
        llm.generate([prompt], sp)
        print(f"      第 {i + 1} 轮完成")

    F.linear, torch.mm, torch.matmul = orig_linear, orig_mm, orig_matmul

    # ---- 聚合 ----
    by_nk = collections.defaultdict(collections.Counter)
    for (m, n, k), c in rec.items():
        by_nk[(n, k)][m] += c

    rows = []
    for (n, k), ms in by_nk.items():
        mv = sorted(ms)
        rows.append({
            "N": n,
            "K": k,
            "weight_mb": round(n * k * 2 / 1e6, 1),
            "calls": sum(ms.values()),
            "m_values": mv[:6] + (["..."] if len(mv) > 6 else []),
            "guess": classify(n, k),
        })
    rows.sort(key=lambda r: -r["weight_mb"])

    total_calls = sum(r["calls"] for r in rows)
    print(f"\n[3/3] 共 {len(rows)} 种 (N, K) 组合，{total_calls} 次调用\n")
    print(f"{'N':>8} {'K':>7} {'权重MB':>8} {'调用':>8}  {'M 取值':<18} 推测")
    print("-" * 96)
    for r in rows:
        mv = ",".join(str(x) for x in r["m_values"])
        print(f"{r['N']:>8} {r['K']:>7} {r['weight_mb']:>8.1f} {r['calls']:>8}  "
              f"{mv:<18} {r['guess']}")

    decode_rows = [r for r in rows if 1 in r["m_values"]]
    if decode_rows:
        print("\n--- M=1（decode 阶段）的 GEMV，按权重体积排序 ---")
        print(f"{'N':>8} {'K':>7} {'权重MB':>8} {'调用':>8} 推测")
        print("-" * 72)
        for r in decode_rows:
            print(f"{r['N']:>8} {r['K']:>7} {r['weight_mb']:>8.1f} "
                  f"{r['calls']:>8} {r['guess']}")

    if total_calls < 1000:
        print("\n⚠ 只记录到 %d 次调用，明显偏少。" % total_calls)
        print("  说明 GEMM 走了 C++ custom op、绕过了 Python 层。改用 rocBLAS trace：")
        print("    ROCBLAS_LAYER=3 python tools/probe_gemm.py ... 2> logs/rocblas_trace.log")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"rounds": args.rounds, "total_calls": total_calls,
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {args.out}")


if __name__ == "__main__":
    main()
