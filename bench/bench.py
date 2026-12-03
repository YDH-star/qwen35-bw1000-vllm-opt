#!/usr/bin/env python3
"""标准基线压测：固定 workload，每项 3 次取中位数。

用法:
    python bench.py [输出CSV路径]

设计要点:
  - 三个场景分别压 decode 短/中、prefill 长，因为两者瓶颈不同
  - temperature=0 + 关 thinking，保证输出长度可复现
  - 每项跑 3 次取中位数，抵消共享节点的邻居干扰
"""
import json
import os
import statistics
import sys
import time
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "qwen3.5-27b"
RUNS = 3

CASES = [
    ("decode_256", "写一段200字的中文自我介绍", 256),
    ("decode_512", "请详细解释什么是异构计算，至少写300字", 512),
    ("prefill_2k", "请阅读并总结：" + "人工智能是研究如何让机器模拟人类智能的学科。" * 90, 64),
]


def once(prompt, max_tokens):
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(
        URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    return time.perf_counter() - t0, data["usage"]


def warmup():
    """预热两条路径：短 prompt 走 decode，长 prompt 走 prefill。

    不预热的话首次请求会带上编译/图捕获开销。实测 prefill_2k 首次 13.95s、
    后两次 4.76s，差 194%，会把中位数拉偏。
    """
    print("--- 预热（不计入结果）---")
    t1, _ = once("介绍一下你自己", 32)
    t2, _ = once("人工智能是研究如何让机器模拟人类智能的学科。" * 200, 8)
    print(f"    decode 路径 {t1:.2f}s / prefill 路径 {t2:.2f}s\n")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "result.csv"
    parent = os.path.dirname(os.path.abspath(out))
    if parent:
        os.makedirs(parent, exist_ok=True)

    warmup()

    print(f"{'case':12s} {'run':>3s} {'sec':>8s} {'in':>5s} {'out':>5s} {'tok/s':>7s}")
    rows = []
    for name, prompt, mt in CASES:
        secs, ins, outs = [], [], []
        for i in range(RUNS):
            dt, usage = once(prompt, mt)
            n_out = usage["completion_tokens"]
            secs.append(dt)
            ins.append(usage["prompt_tokens"])
            outs.append(n_out)
            print(f"{name:12s} {i+1:3d} {dt:8.2f} {usage['prompt_tokens']:5d} "
                  f"{n_out:5d} {n_out / dt:7.2f}")
        med_sec = statistics.median(secs)
        med_tps = statistics.median(outs) / med_sec
        rows.append((name, med_sec, statistics.median(ins),
                     statistics.median(outs), med_tps))
        print(f"{'  median':12s} {'':3s} {med_sec:8.2f} {'':5s} {'':5s} {med_tps:7.2f}")

    with open(out, "w", encoding="utf-8") as f:
        f.write("case,median_sec,prompt_tokens,completion_tokens,tok_per_s\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]:.3f},{r[2]:.0f},{r[3]:.0f},{r[4]:.2f}\n")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
