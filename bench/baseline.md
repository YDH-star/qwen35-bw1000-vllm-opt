# 实验台账

> 规则：一次只改一个变量；每组跑 3 次取中位数；方差 > 5% 标 `⚠️抖动`（共享节点邻居干扰）。
> 每个配置必须记录：改动内容、关键参数、tok/s、相对天花板百分比、结论。

固定 workload：`bench/bench.py`，三场景（decode_256 / decode_512 / prefill_2k），
`temperature=0`，`enable_thinking=false`。

---

## B0 · 初始状态（enforce-eager + Perf=manual）

- 时间：2026-12-02 20:30
- vLLM 0.18.1 / torch 2.10.0 / DTK 26.04 / Python 3.10.12
- 参数：`TP=1 max-model-len=16384 gpu-mem-util=0.92 max-num-seqs=8`
  `--enforce-eager` / `--limit-mm-per-prompt '{"image":0,"video":0}'`
- 硬件状态：`hy-smi` → `Perf=manual`，`AvgPwr=82W`（PwrCap 1000W）

| 指标 | 值 |
|---|---|
| decode（256 token） | 53.24 s |
| **decode tok/s** | **4.8** |
| 带宽利用率 | 16%（天花板 29.6 tok/s） |
| KV cache | 29,792 tokens |
| 权重加载 | 988.27 s |

**结论**：严重低效。两个疑点 —— ① `Perf=manual` 说明卡在动态降频档；
② `mode=NONE, cudagraph_mode=NONE` 说明 launch 开销全暴露。

---

## B1 · 拉高卡频率（enforce-eager + Perf=high）

- 时间：2026-12-02 20:40
- **唯一改动**：`hy-smi --setperflevel high`（服务未重启，零成本）
- 频率读数：`mclk 1800MHz / sclk 1500MHz (level 10)` —— 显存与核心本已满频，
  改的是"取消动态降频策略"

| 指标 | B0 | B1 | 变化 |
|---|---|---|---|
| decode（256 token） | 53.24 s | **27.23 s** | **−48.9%** |
| decode tok/s | 4.8 | **9.4** | **1.96×** |
| 带宽利用率 | 16% | **32%** | +16pt |

**结论**：`Perf=manual` 是首因。**先看硬件状态再谈算法优化** —— 这一刀比后面任何算子优化都划算。
剩余 3× 空间，下一步指向 kernel launch 开销。

---

## B2 · 开图（去 enforce-eager + CUDA Graph）

- 状态：**待测**
- 计划改动：去掉 `--enforce-eager`，加 `--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}'`
- 预期：decode 9.4 → 15~20 tok/s（带宽利用率 50~68%）
- 成本：重启 + 权重加载 ~16 min + 图捕获 5~10 min

| 指标 | 预期 | 实测 |
|---|---|---|
| decode tok/s | 15~20 | |
| 首 token 延迟 | 略降 | |

---

## 待办

- [ ] B3 · attention 后端对比（FLASH_ATTN / TRITON_ATTN）
- [ ] B4 · 线性注意力路径（48 层 `causal_conv1d` + `chunk_gated_delta_rule`）
- [ ] B5 · 手写 split-K GEMV（down_proj / gate+up 融合）
- [ ] B6 · 投机解码（`Qwen3_5MTP` 已在 registry 中）
- [ ] KV cache 只 2.98 万 token 的原因定位（vision tower 占 6.7GB？）
