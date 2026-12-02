# Qwen3.5-27B on Hygon BW1000

在单张国产海光 DCU（BW1000，64 GB HBM2E）上部署 27B 全量模型，并用 roofline 分析驱动逐层优化。

**当前**：decode 从 4.8 提升到 9.4 tok/s（1.96×），带宽利用率 16% → 32%，目标 85%。
项目进行中，优化过程与数据全部记录在案。

---

## 为什么这个题目值得做

Qwen3.5-27B 不是标准 Transformer：64 层里 **48 层是 Gated DeltaNet 线性注意力**，
其余 16 层是门控全注意力（3:1 混合），带 MTP 头，原生 262K 上下文。

它把国产卡上做 LLM 推理的三个难点同时摆在台面上：

| 难点 | 具体表现 |
|---|---|
| **访存瓶颈** | decode 每生成一个 token 要把 54 GB 权重完整读一遍，计算强度只有 1 FLOP/byte |
| **混合架构** | 两套注意力机制、两套 cache（paged KV + recurrent state），推理框架要同时管好 |
| **生态适配** | das 版推理栈版本敏感，Python / torch / vLLM 三者必须严格对齐，否则装都装不上 |

---

## 先算清天花板，再谈优化

优化最怕"感觉快了一点"。所以第一步是算清上限：

| 项 | 数值 | 推导 |
|---|---|---|
| 权重体积（BF16） | 54 GB | 27B × 2 bytes |
| decode 计算强度 | **1.0 FLOP/byte** | 每 token 算 54 GFLOP，读 54 GB |
| BW1000 ridge point | **300 FLOP/byte** | 480 TFLOPS ÷ 1.6 TB/s |
| **单卡 decode 天花板** | **29.6 tok/s** | 1.6 TB/s ÷ 54 GB |

计算强度比 ridge point 低 **300 倍** —— decode 是彻底的访存受限，算力完全闲置。

**结论：优化只有两条路 —— 少读字节，或把带宽用得更满。不存在"提升算力利用率"这一选项。**

有了这个基准，每一档优化都能换算成"带宽利用率从 X% 到 Y%"，而不是模糊的"变快了"。

---

## 优化路线：从框架层到算子层

按"改动成本从低到高、收益从大到小"排序，每一层都单独测、单独记录。

### 第一层 · 硬件与框架配置（不改代码）

**① 卡在动态降频档上**

`hy-smi` 显示 `Perf=manual`、功耗 82 W（功耗上限 1000 W）。卡被动降频，
带宽只跑出理论值的 16%。

```bash
hy-smi --setperflevel high
```

| | 改前 | 改后 |
|---|---|---|
| 256 token 耗时 | 53.24 s | **27.23 s** |
| tok/s | 4.8 | **9.4** |

一步命令拿到 1.96×，比后续任何算子优化都划算。**先看硬件状态，再谈算法。**

**② 关掉 `--enforce-eager`**

排查阶段用 eager 模式是对的（图捕获会掩盖启动问题），但它同时禁用了
`torch.compile` 和 CUDA Graph：

```
compilation_config: mode=NONE, cudagraph_mode=NONE
```

27B 每生成一个 token 要发几千次 kernel launch，全靠 Python 逐个发。这部分开销正在下一轮优化中消除。

### 第二层 · 算子后端替换

同一份计算换不同实现，不动模型代码：

- **GEMM**：rocBLAS / hipBLASLt / Composable Kernel，按 shape 扫描选最优
- **Attention**：FlashAttention vs Triton unified attention
- **线性注意力**：`causal_conv1d`、`chunk_gated_delta_rule` 的实现选择（这个模型 48 层走这条路）

### 第三层 · 手写 kernel

decode 阶段 M=1 的 GEMV 是纯带宽受限，通用库的 tile 策略对 M=1 浪费严重。
计划用 Triton → HIP 逐级实现 split-K GEMV，替换 `down_proj` 和 `gate+up` 两个热点投影，
目标是逼近 **85% of peak bandwidth**，并给出 M=1..64 的完整扫描曲线
（诚实呈现在什么 shape 上手写实现会输给通用库）。

---

## 环境

| 项 | 值 |
|---|---|
| 加速卡 | 海光 BW1000 × 1（`gfx936` / 64 GB HBM2E / 1.6 TB/s / FP16 480 TFLOPS） |
| DTK | 26.04 |
| Python | 3.10.12 |
| PyTorch | 2.10.0+das |
| vLLM | 0.18.1（hcu 平台插件） |
| flash_attn / Triton | 2.8.3 / 3.5.0 |
| 平台 | SCNet 超算互联网 |

完整的版本链、路径映射与踩坑记录见 [`docs/env.md`](docs/env.md)。

---

## 复现

```bash
# 环境自检（含带宽 microbench，测出后面算 % of peak 的分母）
python tools/check_env.py

# 起服务（graph 模式 = 开 compile + CUDA Graph）
bash scripts/serve.sh start graph
bash scripts/serve.sh wait

# 标准压测（3 场景 × 3 次取中位数）
python bench/bench.py bench/result.csv
```

`scripts/serve.sh` 同时提供 `stop` / `logs` / `status`，单卡参数已按 54 GB 权重配好。

---

## 目录

```
├── bench/          压测脚本与实验台账
├── scripts/        环境变量、服务管理、同步
├── tools/          环境自检 + roofline 速算
└── docs/           环境记录与踩坑
```

---

## 一个细节

这个模型是 `Qwen3_5ForConditionalGeneration`（带视觉编码器）。vLLM 启动时会跑
`profile_run` 构造假输入测显存峰值，其中假视频产生 229384 个 token，超过视觉编码器的
131072 上限，直接崩溃 —— 而报错信息是：

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

真正的错误在几十行之前。解法是显式声明纯文本用途：

```bash
--limit-mm-per-prompt '{"image":0,"video":0}'
```

更多同类问题记在 [`docs/env.md`](docs/env.md) 的踩坑章节。
