# Qwen3.5-27B · 海光 BW1000 推理部署与算子优化

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-0.18.1-6A5ACD)
![DCU](https://img.shields.io/badge/Hygon%20DCU-BW1000%20gfx936-1D9E75)
![DTK](https://img.shields.io/badge/DTK-26.04-534AB7)
![Model](https://img.shields.io/badge/Model-Qwen3.5--27B-BA7517)
![Task](https://img.shields.io/badge/Task-LLM%20Inference-185FA5)

在单张国产海光 DCU（BW1000 / gfx936 / 64 GB HBM2E）上用 vLLM 部署 Qwen3.5-27B 全量 BF16 权重，
以 roofline 建模定位瓶颈，逐层优化到算子级。

> Stage 0–3 已完成：环境搭建、模型跑通、度量体系、算子优化。
> 当前 21.1 tok/s（84.1% of peak），距实测可达上限 24.9 还差一步。
> 下表的数字全部是实测的。

---

## 结果

| 指标 | Baseline | 当前 | 天花板 |
|---|---|---|---|
| **decode 吞吐** | 4.8 tok/s | **21.1 tok/s** | 24.9 tok/s |
| 256 token 端到端耗时 | 53.24 s | **12.15 s** | — |
| **带宽利用率** | 19.2% | **84.1%** | 100% |
| KV cache 容量（实测） | 29,792 token | 同左 | — |
| 权重加载 | 988 s（冷）/ 72 s（热） | 同左 | — |

**当前配置**：`hy-smi --setperflevel high` + CUDA Graph + 三个 GEMM 层走 custom op pad + TP=1。

相对 baseline 提升 **4.39×**，分四档：

| 档 | 手段 | 增益 | 改了什么 |
|---|---|---|---|
| 1 | `hy-smi --setperflevel high` | 1.96× | 一条命令 |
| 2 | 去 `--enforce-eager` 开图 | 1.51× | 启动参数 |
| 3 | `gate_up` 的 custom op | 1.26× | 一个算子 |
| 4 | 推广到 `in_proj` + `qkv` | 1.18× | 两个算子 |

前两档没动模型代码，后两档共动了三个 GEMM 层。

![decode 吞吐的四个台阶](docs/images/throughput_progression.svg)

> **指标口径声明**
>
> 1. `tok/s` = `completion_tokens ÷ 端到端耗时`，**含 prefill**，非纯 decode 速率。
>    固定 workload 为 256 token 输出、`temperature=0`、`enable_thinking=false`，保证长度可复现。
> 2. 每项跑 3 次取**中位数**。测试环境为 1/8 共享节点（15 核 / 59 GB，非独占），
>    方差超 5% 的数据作废重测。
> 3. 「天花板 24.9 tok/s」按**实测可达带宽 1346 GB/s** 计算，不是标称 1600。该值来自
>    `tools/check_env.py` 的 copy 双向 microbench，并被真实 GEMM 佐证（`lm_head` 实测
>    1339 GB/s）。**用标称值算会高估到 29.6，所有百分比随之失真**。
>
>    注：早期版本误用 read 单向带宽 1246 做分母（`torch.sum` 的归约开销导致低估），
>    使所有百分比虚高约 8%，已于 2026-12-07 全面修正。
> 4. KV cache 与带宽利用率均为单轮实测，随上下文长度和并发数变化。

---

## Roofline 分析

要判断 4.8 tok/s 是卡的问题还是配置的问题，得先知道理论上限在哪。

| 项 | 数值 | 推导 |
|---|---|---|
| 权重体积（BF16） | 54 GB | 27B × 2 bytes |
| 每 token 计算量 | 54 GFLOP | 2 × 27B |
| **decode 计算强度** | **1.0 FLOP/byte** | 54 GFLOP ÷ 54 GB |
| BW1000 算力 | 480 TFLOPS | FP16/BF16 |
| BW1000 带宽（标称） | 1.6 TB/s | HBM2E |
| **实测可达带宽** | **1346 GB/s** | copy 双向 microbench，达标的 84.1% |
| **Ridge point** | **300 FLOP/byte** | 480 T ÷ 1.6 T |
| **单卡 decode 天花板** | **24.9 tok/s** | **1346 GB/s** ÷ 54 GB |

计算强度只有 1.0 FLOP/byte，而这张卡的 ridge point 是 300。也就是说 decode 阶段基本不用算力，时间全花在搬权重上。可以动的只有两件事：少读点字节，或者把实际带宽提上去。

后面的优化都用带宽利用率来衡量，而不是"快了多少"。

---

## 优化路线

按改动成本从低到高分三层：配置层不改代码，算子层改调用方式，kernel 层自己写。

| 层 | 手段 | 是否改模型代码 | 状态 |
|---|---|---|---|
| 一 · 硬件与框架配置 | 频率策略、CUDA Graph | 否 | ✅ 完成，2.96× |
| 二 · 算子层 | 发现 rocBLAS 的 M=1 慢分支，用 pad 绕开 | 是（3 个 GEMM 层） | ✅ 完成，1.49× |
| 三 · 手写 kernel | Triton GEMV | — | ✅ 写了，但**未采用** |

**结果和计划有偏差，这个偏差本身是结论。** 原计划第三层是主菜（手写 kernel），
第二层只是"换后端试试"。实际做下来正好相反：手写只到 93%，而"骗库走快路径"的
pad 到了 100%，改动还更小。

> **先搞清楚库为什么慢，再决定要不要自己写。**

### 第一层 · 硬件与框架配置

| 档 | 改动 | 收益 | 机制 |
|---|---|---|---|
| 1 | **`hy-smi --setperflevel high`** | 4.8 → **9.4 tok/s**（1.96×） | 卡初始为 `Perf=manual`，随负载降频 |
| 2 | 去掉 `--enforce-eager`，开 CUDA Graph | 9.4 → **14.2 tok/s**（1.51×） | 消掉每 token 约 36 ms 的 kernel launch 开销 |

第 1 档排在最前，是因为 `hy-smi` 显示功耗只有 82 W，而功耗上限是 1000 W。
卡没跑满频的时候去调 kernel，测出来的数据没有意义。

调度参数（`max-num-seqs`、`max-model-len`）没有单独做一档 —— 单请求 decode 场景下
它们不影响每 token 时间，只在并发时才起作用。

### 第二层 · 算子层（实际的主战场）

原计划是"换后端"：rocBLAS / hipBLASLt / CK 互相替换。实际走的是一条更有效的路：

| 步骤 | 发现 | 结果 |
|---|---|---|
| 1 | 测 rocBLAS 的 M=1 带宽 | 只有 50~57% of peak，而 M=2 就到 100% |
| 2 | 把输入 pad 到 M=2 | 0.286 ms，**比手写 Triton 还快 7%** |
| 3 | 接进 vLLM | eager 无效 → 图执行无效 → `custom_op` 才成 |
| 4 | 推广到其余 M=1 GEMM | 六层里三层中招，17.9 → **21.1 tok/s** |

**关键判断**：问题不是"库实现得差"，而是"库对 M=1 选错了一条分支"。搞清楚这一点，
最优解就从"写更快的 kernel"变成"让库走它自己的快路径"。

六层 M=1 GEMM 逐个测过之后，**只有三层中招**，另外三层（`down` / `o_proj` / `lm_head`）
本来就是快路径。完整表格和接入过程见下节「从 14.2 到 21.1：三个 GEMM 层」。

### 第三层 · 手写 kernel（做了，但没采用）

Triton 版 GEMV 达到 **93.0% of peak**（0.308 ms），比 rocBLAS 的 56.1%（0.510 ms）快 65%。
但 pad 方案到 100.1%（0.286 ms），**比手写还快 7%**。

所以最终没上 Triton，代码保留在 `kernels/gemv_bench.py` 作为对照。
它证明了一件事：**当瓶颈在库的选择策略而不是 kernel 质量时，两行 pad 能赢过三天的
kernel 开发。** 这个结论比"我写了个快 65% 的 kernel"更难得到，也更有用。

---

## 瓶颈在哪

用 DTK 自带的 `hipprof` 抓 decode 阶段的 kernel 分布（10 轮 × 64 token，98 种 kernel）：

![decode 阶段算子耗时分布](docs/images/kernel_breakdown.svg)

| 类别 | 占比 | 主要 kernel |
|---|---|---|
| **GEMM** | **65%** | `MT64x32x32` 43.9% / `MT32x16x4` 14.7% |
| **逐元素 / 融合** | **30%** | `vectorized_elementwise` 27.2% |
| 线性注意力 | 3% | `chunk_fwd` 1.2% / `fused_recurrent` 0.7% |
| 其他 | 2% | memcpy、规约 |

三个判断：

1. **线性注意力不是瓶颈。** 原本以为 48 层 Gated DeltaNet 是隐藏开销，数据否掉了 ——
   vLLM 内置的 Triton 实现只占 3%。
2. **GEMM 的 tile 选得不对。** decode 时 M=1，却在用 32×16 和 64×32 的 tile，
   行方向利用率只有 1/32。这是 `MT32x16x4` 那 14.7% 的直接成因。
3. **逐元素 30% 被插桩放大。** hipprof 给每个 kernel 加 begin/end 开销，小 kernel 被高估，
   真实约 15–20%。即使打折，也是算子融合的靶子。

### 每 token 到底读了哪些权重

`tools/probe_gemm.py` 记录每次 GEMM 的 `(M, N, K)`，按 decode（M=1）的调用次数折算到单 token：

| 层 | shape (N×K) | 每次读 | 次/token | 合计 | 占比 |
|---|---|---|---|---|---|
| MLP gate+up | 34816×5120 | 356 MB | 64 | **22.28 GiB** | **44.5%** |
| MLP down | 5120×17408 | 178 MB | 64 | **11.14 GiB** | **22.3%** |
| 线性注意力 in_proj | 16384×5120 | 168 MB | 48 | 7.86 GiB | 15.7% |
| 输出投影 o_proj | 5120×6144 | 63 MB | 64 | 3.93 GiB | 7.9% |
| lm_head | 248320×5120 | 2.5 GB | 1 | 2.48 GiB | 5.0% |
| 全注意力 qkv | 14336×5120 | 147 MB | 16 | 2.29 GiB | 4.6% |
| 线性注意力 b/a | 96×5120 | 1 MB | 48 | 0.05 GiB | 0.1% |
| **合计** | | | **305 次** | **50.04 GiB** | 100% |

两个 MLP 投影合计 **66.8%**。按 1346 GB/s 算，读满这 50 GiB 的理论下限是 39.9 ms/token，
实测 70.4 ms —— **43% 的时间不在"搬权重"上**，落在 kernel 效率、逐元素算子和调度残差里。

这张表也解释了为什么靶子是 gate_up 和 down：其余五个加起来只占三分之一。

完整 kernel 表和口径说明见 [docs/PERFORMANCE.md](docs/PERFORMANCE.md) §4.3。

---

## 从 14.2 到 21.1：三个 GEMM 层

`gate_up`（34816×5120）占 44.5% 的权重字节，按计划应该写一个 GEMV kernel 替换 rocBLAS。
先测 baseline，结果和预期相反：

![GEMV 带宽对比](docs/images/gemv_bandwidth.svg)

| 实现 | 耗时 | 带宽 | % of peak |
|---|---|---|---|
| rocBLAS（M=1） | 0.510 ms | 699 GB/s | 56.1% |
| 手写 Triton | 0.308 ms | 1158 GB/s | 93.0% |
| **rocBLAS + pad 到 M=2** | **0.286 ms** | **1247 GB/s** | **100.1%** |
| 理论下限 | 0.286 ms | 1246 GB/s | 100% |

**rocBLAS 在 M=1 时走一条专门的 GEMV 分支，带宽只有一半；M=2 就切回 GEMM 分支，
直接拉满。** 把输入复制成 2 行喂进去、算完丢掉第二行，就绕开了那条慢路径 ——
比手写 kernel 还快 7%。代价是多算一行（算力本来闲置），收益是访存效率翻一倍。

0.286 ms 正好等于理论下限，这一层没有进一步空间。

### 但真正接进去花了四次尝试

| 尝试 | 做法 | 结果 |
|---|---|---|
| 1 | eager 下 pad | 9.08 vs 9.4，**更慢**。pad 的 Python 开销 20.9 ms/token，吃掉了 13.9 ms 收益 |
| 2 | 图执行 + 普通 Python 分支 | 14.13，**等于没做** |
| 3 | 清编译缓存重跑 | 14.10，**还是没做** |
| 4 | **分支藏进 `torch.library.custom_op`** | **17.86** ✅ |

第 2、3 次失败的原因值得记：vLLM 的 `compilation_config` 里有 `evaluate_guards: False`，
Dynamo 编译一次后**不再检查形状假设**。而 AOT compile 发生在 `profile_run` 里，
喂的是 prefill 尺寸的假输入，于是 `if x.shape[0] == 1` 在编译期被判成 False，
图里永远录不到 pad 路径；之后 decode 真的 M=1 也不会重编译。

`custom_op` 对 Dynamo 是黑盒 —— 整块进图，内部条件在**运行时**求值。
CUDA Graph 按 `capture_sizes` 分别捕获，M=1 那一份自然录到 pad 路径。

### 三个踩出来的坑

1. **在编译路径里 `print` 会直接崩引擎**。vLLM 用 fullgraph，遇到无法追踪的 builtin 抛
   `Unsupported`。症状是权重加载完（8.5 分钟）后立刻失败，报错只有一行
   `EngineCore failed to start`，真因在日志更上面。
2. **`torch_aot_compile/` 会残留半成品缓存**。崩溃前写下的不完整产物会在下次启动被加载，
   表现为"图捕获 4/4 成功但行为是旧的"——不报错，比崩溃难查。
   改了 `apply` 层代码必须 `rm -rf ~/.cache/vllm`。
3. **eager 下评估 kernel 优化，结论可能是反的**。eager 的瓶颈在 Python，而收益在 kernel。
   第 1 次尝试就是这么被误判成"pad 无效"的，直到现场计时量出 M=1 0.502 / M=2 0.285 才翻案。

### 同样的方法，另外两层也中招

`gate_up` 成功之后很自然会问：其他层是不是也一样？

`gemv_bench.py --quick` 把 E07 普查出的六个 M=1 GEMM 各跑一遍 M=1/2/4，几秒出结果：

| shape | 字节占比 | M=1 | M=2 | 比值 | 结论 |
|---|---|---|---|---|---|
| gate_up 34816×5120 | 44.5% | 57.5% | 104.4% | 1.82× | 已做 |
| down 5120×17408 | 22.3% | 95.0% | 95.7% | 1.01× | 本来就快 |
| **in_proj 16384×5120** | 15.7% | **56.3%** | **100.7%** | **1.79×** | ✅ |
| o_proj 5120×6144 | 7.9% | 99.4% | 99.3% | 1.00× | 本来就快 |
| lm_head 248320×5120 | 5.0% | 107.5% | 107.2% | 1.00× | 本来就快 |
| **qkv 14336×5120** | 4.6% | **50.4%** | **100.6%** | **2.00×** | ✅ |

**六个里三个中招。** 把 `TARGETS` 扩到三层，17.9 → 21.1 tok/s（+17.9%）。

慢分支与 shape 有关，不是所有 M=1 GEMM 都有问题 —— 这条如果只看 gate_up 一个样本，
很容易得出"所有层都能 pad"的错误结论。

**代价**：`GPU KV cache size` 从 29,792 降到 21,952 token（三个层各自的静态 buffer 被
graph pool 留住）。单请求吞吐不受影响，但 8 并发跑不满。

> `down_proj`（22.3%）始终没有动：rocBLAS 已经是 94.9%，手写反而慢 2.9%。
> 三层看起来都是"大 GEMV"，实际能打的和不能打的一目了然，只有实测才知道。

---

## 环境

| 项 | 版本 / 值 |
|---|---|
| 加速卡 | 海光 DCU BW1000 × 1（`gfx936:sramecc+:xnack-`，64 GB HBM2E / 1.6 TB/s） |
| 工具链 | DTK 26.04（HIP 6.3.26093） |
| 框架 | PyTorch 2.10.0+das / vLLM 0.18.1（`vllm_hcu` 平台插件） |
| 算子库 | flash_attn 2.8.3 / Triton 3.5.0 |
| Python | 3.10.12 |
| 平台 | SCNet 超算互联网 · 华中一区【AR】· 15 核 / 59 GB（1/8 节点） |
| 镜像 | `xinferece-vllm018-dtk26.04-jupyter`（52.47 GB） |

完整版本链、路径映射与踩坑见 [docs/env.md](docs/env.md)。

**约束说明**：容器默认无外网，需平台代理；das 版 vLLM 的 wheel 带 `torchXXX` 后缀，
必须与 torch 版本严格对齐（`torch 2.10` 只能装 `*.torch2100`）。
这些限制不影响结论，只是让环境搭建多花了不少时间。

---

## 快速开始

### 1. 获取模型

平台「AI 社区 → 模型库」搜 `Qwen3.5-27B`，克隆到控制台（华中一区）。
**不要选 FP8 版本** —— BW1000 不支持 FP8 权重。

```bash
export MODEL_PATH=/root/private_data/SothisAI/model/Aihub/Qwen3.5-27B/main/Qwen3.5-27B
```

### 2. 环境自检

```bash
python tools/check_env.py
```

输出三部分：版本与设备、**显存带宽 microbench**（后面算 % of peak 的分母）、
Qwen3.5 算子探针（`registry` 里是否有 `Qwen3_5`）。

### 3. 起服务

```bash
bash scripts/serve.sh start graph    # graph 模式 = 开 compile + CUDA Graph
bash scripts/serve.sh wait           # 自动盯日志，最多 40 分钟
bash scripts/serve.sh logs 40        # 看日志
bash scripts/serve.sh status         # 进程 + 显存
```

首次启动约 20 分钟（权重 16 分钟 + 图捕获 5–10 分钟）。单卡参数已按 54 GB 权重配好：

| 参数 | 值 | 依据 |
|---|---|---|
| `--tensor-parallel-size` | 1 | 单卡 |
| `--max-model-len` | 16384 | KV 实测 2.19 万 token（三层 pad 后） |
| `--gpu-memory-utilization` | 0.92 | 权重 50.3 GiB，留 8.5 GiB |
| `--limit-mm-per-prompt` | `{"image":0,"video":0}` | 纯文本用途，见「已知问题 1」 |

### 4. 压测

```bash
python bench/bench.py bench/result.csv
```

三场景（decode 256 / decode 512 / prefill 2k）× 每项 3 次取中位数。

---

## 项目结构

```
.
├── README.md                 本文件
├── experiments.md            实验台账：假设 → 判据 → 结果 → 结论
├── bench/
│   └── bench.py              标准压测（3 场景 × 3 次取中位数）
├── kernels/
│   └── gemv_bench.py         standalone GEMV bench（rocBLAS vs Triton，随机权重）
├── scripts/
│   ├── env.sh                环境变量（代理用占位符，密码不入库）
│   ├── serve.sh              服务管理 start|stop|logs|status|wait|verify
│   └── sync.sh               本地↔容器同步 pack|push|pull
├── tools/
│   ├── check_env.py          环境自检 + 带宽 microbench + roofline 速算
│   ├── profile_offline.py    离线跑模型供 hipprof 采样
│   └── probe_gemm.py         探测每个 GEMM 的真实 (M, N, K)
├── logs/                     运行期日志（入库的只有说明文件）
└── docs/
    ├── REPORT.md             技术报告（7 章：边界 → 参数 → 优化 → 排查）
    ├── PERFORMANCE.md        性能基准、测量方法与瓶颈分析
    ├── env.md                环境记录与踩坑
    └── images/
        └── kernel_breakdown.svg   decode 算子耗时分布
```

`experiments.md` 记实验过程，`PERFORMANCE.md` 记测量方法，`REPORT.md` 记设计推导，三份内容不重复。

---

## 关键实现

### 模型架构

`config.json` 实测（与公开资料一致）：

| 项 | 值 |
|---|---|
| architectures | `Qwen3_5ForConditionalGeneration`（多模态外层，带视觉编码器） |
| num_hidden_layers | **64** |
| hidden_size / intermediate_size | 5120 / 17408 |
| 全注意力 | 24 Q heads / **4 KV heads**（GQA），head_dim 256 |
| **混合比例** | 每 4 层 = 3 层 Gated DeltaNet + 1 层全注意力 → **48 线性 + 16 全** |
| 线性注意力 | 48 value heads / 16 key heads，k/v head_dim 128，conv kernel 4 |
| max_position_embeddings | 262144 |

具体有两点影响：

1. **两套 cache 并存** —— 全注意力层要 paged KV，线性注意力层要 recurrent state
   （每序列固定 75 MB + conv cache 3 MB，与上下文长度无关）。推理框架必须同时管好。
2. **KV cache 意外地省** —— 只有 16 层全注意力且仅 4 个 KV head，每 token 仅 **64 KB**。
   这也解释了为什么 64 GB 单卡能撑起 27B：权重占 50.3 GiB，KV 压力远小于同规模标准 Transformer。

### 为什么选单卡

| 并行度 | 每卡需读权重 | 理论 decode 上限 | 说明 |
|---|---|---|---|
| TP=1 | 54 GB | **24.9 tok/s** | 本项目：验证过、无卡间通信、roofline 最纯粹 |
| TP=4 | 13.5 GB | 99.7 tok/s | 后续可扩展方向 |

TP=4 的通信开销不大（128 次 allreduce × 10 KB ≈ 2 MB/token，PCIe 4.0 下约 61 µs，
相对 8.4 ms 的计算时间只占 0.7%）。这里用单卡是因为只申请到一张卡，不是因为单卡更好。

---

## 已知问题与修复

### 1. 多模态 profile_run 造虚假视频导致崩溃（已修复）

**现象**：服务启动时报

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

报错信息里没有任何有意义的线索。

**诊断**：vLLM V1 的 engine core 跑在独立子进程，`Failed core proc(s): {}` 里的**空集合**
意味着它被系统杀掉、主进程拿不到退出码，所以没有 traceback。必须往前翻日志。

**根因**：`profile_run` 阶段会构造 dummy 多模态输入测显存峰值，默认假视频产生
**229384 token**，超过视觉编码器的 **131072** 上限 → 位置编码索引越界：

```
Token indices sequence length is longer than the specified maximum
sequence length for this model (229384 > 131072)
```

**修复**：显式声明纯文本用途

```bash
--limit-mm-per-prompt '{"image":0,"video":0}'
```

启动日志会确认 `All limits of multimodal modalities ... set to 0, running in text-only mode.`

> 记一下这个特征：`Failed core proc(s): {}` 里是空集合，说明子进程被系统杀掉了，不是代码逻辑错。
> 这种情况主进程只会抛一句笼统的报错，真正的原因在日志更上面。

### 2. 卡默认跑在动态降频档（代价 1.96×）

**现象**：`hy-smi` 显示 `Perf=manual`、`AvgPwr=82 W`，而 `PwrCap=1000 W`。

**诊断**：显存与核心频率本身都是满档（`mclk 1800 MHz` / `sclk 1500 MHz level 10`），
问题在**降频策略** —— manual 模式下频率随负载回落，decode 这种纯访存负载一掉频，
带宽直接打折。

**修复**：

```bash
hy-smi --setperflevel high
```

**效果**：256 token 耗时 53.24 → 27.23 s，吞吐 4.8 → 9.4 tok/s（**1.96×**），
带宽利用率 19.2% → 37.5%。**服务无需重启。**

### 3. `--enforce-eager` 会同时关掉 compile 和图（待处理）

排查阶段用 eager 模式是正确的（图捕获会把启动问题伪装成"卡住"），但它一次禁用两样东西：

```
Enforce eager set, disabling torch.compile and CUDAGraphs
compilation_config: mode=NONE, cudagraph_mode=NONE
```

27B 每生成一个 token 要发几千次 kernel launch。这一项正在下一轮优化中消除。

### 4. das 版 vLLM 的 `torchXXX` 后缀是硬约束（已规避）

```
PyTorch 2.9.0  →  torch 2.9.0+das.opt1.dtk2604  →  只能装 *.torch290
PyTorch 2.10.x →  torch 2.10.0+das...           →  只能装 *.torch2100
```

装错报 `undefined symbol`。DAS 官方源 `https://pypi.sourcefind.cn/release/dtk2604/`
在该通道下 vLLM 只有 0.11.0 / 0.9.2，**registry 里不含 `Qwen3_5`** —— 这就是最终改用
预装 0.18.1 的社区镜像、而不是手工装 wheel 的原因。

### 5. 在 das 源上 `pip install` 会看似卡死（已规避）

本地版本号（`+das.opt1.dtk2604.torch290`）参与依赖回溯，解析器极慢。

处理：先用 `pip download --no-deps` 只取 wheel（38 MB 几十秒下完），
`ZipFile` 直接查内容，确认有没有需要的模型实现，再决定装不装。

> 这条方法后来直接省掉一轮 20 分钟的无效安装 —— 查完发现该版本根本没有 `qwen3_5`。

---

## Roadmap

- [x] 环境搭建 + 模型跑通（Stage 0 / 1）
- [x] 开 CUDA Graph + torch.compile（1.51×，带宽利用率 37.5% → 56.4%）
- [x] 抓 decode 算子分布，收敛优化靶子（GEMM 65% / 逐元素 30% / 线性注意力 3%）
- [x] 定位 GEMV 瓶颈：rocBLAS 在 M=1 只跑到 56%，pad 到 M=2 后 100%
- [x] `gate_up` 用 custom op 接入 pad：14.2 → 17.9（+26.3%），带宽 56.4% → 71.3%
- [x] 普查六个 M=1 GEMM，把 pad 推广到 `in_proj` + `qkv`：17.9 → **21.1**（84.1% of peak）
- [x] 修正带宽口径：read 单向 1246 → copy 双向 1346，重算全部百分比
- [ ] 逐元素算子（占 30%，但 hipprof 插桩放大后真实约 13–16%，收益有限）
- [ ] attention 后端（`qkv` 已优化，剩 16 层的 KV 读写）
- [ ] 投机解码（`Qwen3_5MTP` 已确认可用）
- [ ] KV cache 从 2.98 万降到 2.19 万（custom_op 的静态 buffer 占用，需量化）

---

## 引用

```bibtex
@misc{qwen35,
  title  = {Qwen3.5 Technical Report},
  author = {Qwen Team},
  year   = {2026}
}
```

模型权重遵循 Qwen 原始许可。


