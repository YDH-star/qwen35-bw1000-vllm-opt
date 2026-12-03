#!/usr/bin/env python3
"""离线抓取 vLLM decode 阶段的算子耗时分布。

用法:
    # 先停掉服务（显存不够同时跑两份）
    python tools/profile_offline.py --out /root/private_data/profile
    python tools/profile_offline.py --out /root/private_data/profile --eager

输出:
    trace_<mode>.json     Chrome trace，可用 Perfetto / chrome://tracing 打开
    top_kernels.txt       kernel 耗时 top 20
    分类汇总直接打印到终端
"""
import argparse
import json
import os
import time
from collections import defaultdict

CATEGORY = [
    ("GEMM",        ("gemm", "blas", "matmul", "rocblas", "hipblas", "cutlass", "ck_")),
    ("Attention",   ("attention", "fmha", "flash", "paged", "mla", "sdpa")),
    ("LinearAttn",  ("delta", "conv1d", "chunk", "recurrent", "gated", "scan")),
    ("Elementwise", ("elementwise", "norm", "silu", "rope", "act", "bias", "add", "mul", "copy")),
    ("Memcpy",      ("memcpy", "memset")),
]


def classify(name):
    low = name.lower()
    for cat, keys in CATEGORY:
        if any(k in low for k in keys):
            return cat
    return "Other"


def analyze(trace_path, topn=20):
    with open(trace_path, encoding="utf-8") as f:
        data = json.load(f)
    evts = data.get("traceEvents", data) if isinstance(data, dict) else data

    per_kernel = defaultdict(lambda: [0.0, 0])
    per_cat = defaultdict(lambda: [0.0, 0])
    total_us = 0.0
    for e in evts:
        if e.get("ph") != "X":
            continue
        if e.get("cat", "") not in ("kernel", "Kernel", "gpu_op", "KernelExecution"):
            continue
        dur = float(e.get("dur", 0))
        name = e.get("name", "?")
        per_kernel[name][0] += dur
        per_kernel[name][1] += 1
        c = classify(name)
        per_cat[c][0] += dur
        per_cat[c][1] += 1
        total_us += dur

    if total_us == 0:
        print("!! 没解析到 kernel 事件，检查 cat 字段名")
        return

    print(f"\n{'='*72}\ntrace: {trace_path}")
    print(f"kernel 总耗时: {total_us/1000:.1f} ms\n{'='*72}")

    print(f"\n{'类别':<14}{'耗时(ms)':>10}{'占比':>8}{'调用次数':>10}")
    print("-" * 44)
    for c, (us, cnt) in sorted(per_cat.items(), key=lambda x: -x[1][0]):
        print(f"{c:<14}{us/1000:>10.1f}{us/total_us*100:>7.1f}%{cnt:>10}")

    print(f"\n{'kernel 名（前 20）':<52}{'耗时(ms)':>10}{'占比':>8}")
    print("-" * 72)
    rows = sorted(per_kernel.items(), key=lambda x: -x[1][0])[:topn]
    lines = []
    for name, (us, cnt) in rows:
        short = name if len(name) <= 50 else name[:47] + "..."
        line = f"{short:<52}{us/1000:>10.1f}{us/total_us*100:>7.1f}%"
        print(line)
        lines.append(f"{name}\t{us/1000:.2f}\t{us/total_us*100:.1f}%\t{cnt}")

    out = os.path.join(os.path.dirname(trace_path), "top_kernels.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("kernel\tms\tpct\tcalls\n")
        f.write("\n".join(lines))
    print(f"\n明细已写入 {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/private_data/SothisAI/model/Aihub/"
                                       "Qwen3.5-27B/main/Qwen3.5-27B")
    ap.add_argument("--out", default="/root/private_data/profile")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--eager", action="store_true", help="用 eager 模式（默认开图）")
    ap.add_argument("--no-torch-prof", action="store_true",
                    help="跳过 torch.profiler（DCU 上抓不到 kernel，用 hipprof 包住时打开）")
    args = ap.parse_args()

    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx936")
    os.environ.setdefault("VLLM_FASTSAFETENSORS_QUEUE_SIZE", "8")
    os.makedirs(args.out, exist_ok=True)

    from vllm import LLM, SamplingParams

    mode = "eager" if args.eager else "graph"
    print(f"[1/4] 加载模型（{mode} 模式）...")
    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=16384,
        gpu_memory_utilization=0.92,
        max_num_seqs=8,
        limit_mm_per_prompt={"image": 0, "video": 0},
        trust_remote_code=True,
        enforce_eager=args.eager,
        disable_log_stats=True,
    )
    print(f"      加载耗时 {time.time()-t0:.0f}s")

    sp = SamplingParams(max_tokens=args.max_tokens, temperature=0)
    prompt = "写一段关于人工智能的说明"

    print("[2/4] 预热 3 次 ...")
    for _ in range(3):
        llm.generate([prompt], sp)

    print(f"[3/4] 抓取 {args.rounds} 轮 decode ...")

    if args.no_torch_prof:
        print("      跳过 torch.profiler（由 hipprof 采集）")
        t0 = time.time()
        for _ in range(args.rounds):
            llm.generate([prompt], sp)
        dt = time.time() - t0
        print(f"      {args.rounds} 轮耗时 {dt:.1f}s（{dt/args.rounds*1000:.0f} ms/轮）")
        print("[4/4] 跳过解析，看 hipprof 输出的 .hipkernel.csv")
        return

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(args.rounds):
            llm.generate([prompt], sp)

    trace_path = os.path.join(args.out, f"trace_{mode}.json")
    prof.export_chrome_trace(trace_path)
    print(f"      trace → {trace_path}")

    print("[4/4] 解析 ...")
    analyze(trace_path)


if __name__ == "__main__":
    main()
