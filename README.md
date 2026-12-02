# Qwen3.5-27B · 海光 BW1000 推理部署与算子优化

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-0.18.1-6A5ACD)
![DCU](https://img.shields.io/badge/Hygon%20DCU-BW1000%20gfx936-1D9E75)
![DTK](https://img.shields.io/badge/DTK-26.04-534AB7)
![Model](https://img.shields.io/badge/Model-Qwen3.5--27B-BA7517)
![Task](https://img.shields.io/badge/Task-LLM%20Inference-185FA5)

在单张国产海光 DCU（BW1000 / gfx936 / 64 GB HBM2E）上用 vLLM 部署 Qwen3.5-27B 全量 BF16 权重，
以 roofline 建模定位瓶颈，逐层优化到算子级。

> 项目进行中：已完成 Stage 0（环境）与 Stage 1（跑通），Stage 2 度量进行中。
> 下表是**已经测出来的真实数据**，未完成的部分明确标注为计划，不做预估性吹嘘。

---

## 结果

| 指标 | Baseline | 当前 | 天花板 |
|---|---|---|---|
| **decode 吞吐** | 4.8 tok/s | **9.4 tok/s** | 23.1 tok/s |
| 256 token 端到端耗时 | 53.24 s | **27.23 s** | — |
| **带宽利用率** | 20.8% | **40.9%** | 100% |
| KV cache 容量（实测） | 29,792 token | 同左 | — |
| 权重加载 | 988 s | 同左 | — |

**当前配置**：`hy-smi --setperflevel high` + vLLM 0.18.1 + `--enforce-eager` + TP=1。
相对 baseline 吞吐 **1.96×**，且这是一条命令、零代码改动的收益。

> **指标口径声明**
>
> 1. `tok/s` = `completion_tokens ÷ 端到端耗时`，**含 prefill**，非纯 decode 速率。
>    固定 workload 为 256 token 输出、`temperature=0`、`enable_thinking=false`，保证长度可复现。
> 2. 每项跑 3 次取**中位数**。测试环境为 1/8 共享节点（15 核 / 59 GB，非独占），
>    方差超 5% 的数据作废重测。
> 3. 「天花板 23.1 tok/s」按**实测带宽 1246 GB/s** 计算，不是标称 1600。实测由
>    `tools/check_env.py` 的 microbench 得出（copy 双向 1346 GB/s、read 单向 1246 GB/s），
>    达成标称值的 77.9%。**用标称值算会高估天花板到 29.6，所有百分比随之失真**。
>    实际可达上限约 18–21 tok/s，不能用它论证"还有 N 倍空间"。
> 4. KV cache 与带宽利用率均为单轮实测，随上下文长度和并发数变化。

---

## Roofline：先算清天花板，再谈优化

优化最怕"感觉快了一点"。所以第一步是把这个任务的物理上限算死。

| 项 | 数值 | 推导 |
|---|---|---|
| 权重体积（BF16） | 54 GB | 27B × 2 bytes |
| 每 token 计算量 | 54 GFLOP | 2 × 27B |
| **decode 计算强度** | **1.0 FLOP/byte** | 54 GFLOP ÷ 54 GB |
| BW1000 算力 | 480 TFLOPS | FP16/BF16 |
| BW1000 带宽（标称） | 1.6 TB/s | HBM2E |
| **实测带宽** | **1246 GB/s** | microbench，达标的 77.9% |
| **Ridge point** | **300 FLOP/byte** | 480 T ÷ 1.6 T |
| **单卡 decode 天花板** | **23.1 tok/s** | **1246 GB/s** ÷ 54 GB |

计算强度比 ridge point 低 **300 倍** —— decode 阶段算力几乎完全闲置。

**结论：优化只有两条路 —— 少读字节，或把带宽用得更满。不存在「提升算力利用率」这个选项。**

所以本项目所有优化都换算成「带宽利用率从 X% 到 Y%」，而不是模糊的"变快了"。

---

## 优化路线：三层，按成本从低到高

| 层 | 手段 | 是否改模型代码 | 状态 |
|---|---|---|---|
| 一 · 硬件与框架配置 | 频率策略、Graph、调度参数 | 否 | 进行中 |
| 二 · 算子后端替换 | GEMM / attention / 线性注意力换实现 | 否 | 计划 |
| 三 · 手写 kernel | split-K GEMV 替换通用库 | 是 | 计划 |

### 第一层 · 硬件与框架配置

| 档 | 改动 | 收益 | 机制 |
|---|---|---|---|
| 1 | **`hy-smi --setperflevel high`** | 4.8 → **9.4 tok/s**（1.96×） | 卡初始为 `Perf=manual`，动态降频；带宽 20.8% → 40.9% |
| 2 | 去掉 `--enforce-eager`，开 CUDA Graph | **待重测**（首次测量因服务未真正重启而失效，数据作废） | 见「已知问题 3」，eager 会同时禁用 compile 和图 |

**为什么第 1 档排在最前**：`hy-smi` 显示功耗 82 W，而功耗上限是 1000 W —— 卡只用了 8% 的预算。
**先看硬件状态，再谈算法优化**，这一档比后续任何算子优化都划算。

### 第二层 · 算子后端替换

| 对象 | 候选实现 | 观察点 |
|---|---|---|
| GEMM | rocBLAS / hipBLASLt / Composable Kernel | 按 shape 扫描；M=1 时通用库 tile 策略浪费严重 |
| 全注意力（16 层） | FlashAttention / Triton unified attention | `head_dim=256` 是否被支持 |
| **线性注意力（48 层）** | `causal_conv1d` / `chunk_gated_delta_rule` 的不同实现 | **本模型独有瓶颈，层数是全注意力的 3 倍** |

### 第三层 · 手写 kernel

靶子是 decode 阶段 M=1 的 GEMV（纯带宽受限）。计划 Triton → HIP 两级实现，
目标是逼近 **85% of peak bandwidth**，并给出 M=1..64 的完整扫描曲线 ——
**诚实呈现在什么 shape 上手写实现会输给通用库**。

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
这些限制没有影响任何优化结论，但决定了环境搭建路径。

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
| `--max-model-len` | 16384 | KV 实测仅 2.98 万 token |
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
├── scripts/
│   ├── env.sh                环境变量（代理用占位符，密码不入库）
│   ├── serve.sh              服务管理 start|stop|logs|status|wait
│   └── sync.sh               本地↔容器同步 pack|push|pull
├── tools/
│   └── check_env.py          环境自检 + 带宽 microbench + roofline 速算
└── docs/
    ├── REPORT.md             技术报告（7 章：边界 → 参数 → 优化 → 排查）
    ├── PERFORMANCE.md        性能基准、测量方法与瓶颈分析
    └── env.md                环境记录与踩坑
```

**文档分工**：`experiments.md` 记"试了什么、判据是什么"，
`PERFORMANCE.md` 记"怎么测、测出什么"，`REPORT.md` 记"为什么这样设计"。
三者不重复。

---

## 关键实现

### 模型架构：不是标准 Transformer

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

**这带来两个工程后果**：

1. **两套 cache 并存** —— 全注意力层要 paged KV，线性注意力层要 recurrent state
   （每序列固定 75 MB + conv cache 3 MB，与上下文长度无关）。推理框架必须同时管好。
2. **KV cache 意外地省** —— 只有 16 层全注意力且仅 4 个 KV head，每 token 仅 **64 KB**。
   这也解释了为什么 64 GB 单卡能撑起 27B：权重占 50.3 GiB，KV 压力远小于同规模标准 Transformer。

### 为什么选单卡

| 并行度 | 每卡需读权重 | 理论 decode 上限 | 说明 |
|---|---|---|---|
| TP=1 | 54 GB | 23.1 tok/s | 本项目：验证过、无卡间通信、roofline 最纯粹 |
| TP=4 | 13.5 GB | 118.5 tok/s | 后续可扩展方向 |

TP=4 的通信开销其实很小（128 次 allreduce × 10 KB ≈ 2 MB/token，PCIe 4.0 下约 61 µs，
相对 8.4 ms 的计算时间仅 0.7%）—— 单卡是资源约束下的选择，不是性能最优解。
这一点值得讲清楚：**知道 TP 能线性提速，但当前只有 1 张卡**。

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

> 教训：vLLM V1 里 `Failed core proc(s): {}` 为空 = 子进程被系统杀掉，不是代码逻辑错。
> 主进程的报错永远只有一句，**根因一定在更上面**。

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
带宽利用率 20.8% → 40.9%。**服务无需重启。**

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
- [ ] 开 CUDA Graph + torch.compile（首次测量因服务未重启而失效，待重跑）
- [ ] 定位 KV cache 仅 2.98 万 token 的原因（视觉编码器占约 6.7 GiB？）
- [ ] 算子后端对比矩阵（GEMM / attention / 线性注意力）
- [ ] 手写 split-K GEMV，目标 ≥85% of peak BW
- [ ] 投机解码（registry 中已确认有 `Qwen3_5MTP`）
- [ ] 完整性能报告与收益归因

---

## 引用

```bibtex
@misc{qwen35,
  title  = {Qwen3.5 Technical Report},
  author = {Qwen Team},
  year   = {2026}
}
```

模型权重遵循 Qwen 原始许可。代码采用 MIT License。

---

## 相关项目

- **项目一**：海光 DCU 上的 U-Net 遥感语义分割 —— 视觉负载，数据管线 + 精度 + 推理加速
- **项目三**：从零实现推理框架 —— 调度 + 内存管理 + 图执行

三个项目分别覆盖 CV 负载、LLM 负载和框架底层。
