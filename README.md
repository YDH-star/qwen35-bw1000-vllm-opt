# Qwen3.5-27B 在国产海光 BW1000 上的推理部署与算子级优化

> 就业作品集项目 2 / 3 · LLM 推理服务（Serving）+ 算子级性能优化

在单张海光 BW1000（深算三号，64GB HBM2E）上用 vLLM 部署 Qwen3.5-27B（BF16 全量权重），
从 roofline 建模出发定位访存瓶颈，逐层优化到算子级，每一步都有可复现的性能数据。

---

## 1. 项目定位

Qwen3.5-27B 不是标准 Transformer：64 层里有 **48 层 Gated DeltaNet 线性注意力**、
**16 层门控全注意力**（3:1 混合），带 MTP 头，262K 上下文。

选它是因为它把 LLM 推理的三个难点同时摆在台面上：

| 难点 | 表现 |
|---|---|
| 访存瓶颈 | decode 阶段计算强度只有 **1 FLOP/byte**，算力完全闲置 |
| 混合架构 | 两套注意力、两套 cache（paged KV + recurrent state） |
| 生态适配 | 国产卡的推理栈版本敏感，环境本身就是一道工程题 |

---

## 2. 硬件与软件栈

| 项 | 值 |
|---|---|
| 加速卡 | 海光 BW1000 × 1（`gfx936` / 64GB HBM2E / 1.6 TB/s） |
| 理论算力 | FP16 480 TFLOPS · FP32 60 · FP64 30 |
| CPU / 内存 | 15 核 / 59 GB（1/8 节点共享） |
| DTK | 26.04 |
| Python | 3.10.12 |
| PyTorch | 2.10.0+das |
| vLLM | 0.18.1（hcu 平台插件） |
| flash_attn | 2.8.3 |
| Triton | 3.5.0 |
| 平台 | SCNet 超算互联网 · 华中一区【AR】 |

详细环境记录见 [`docs/env.md`](docs/env.md)。

---

## 3. Roofline：优化的地基

| 项 | 数值 | 推导 |
|---|---|---|
| 权重体积（BF16） | 54 GB | 27B × 2 bytes |
| decode 计算强度 | **1.0 FLOP/byte** | 每 token 算 54 GFLOP，读 54 GB |
| BW1000 ridge point | **300 FLOP/byte** | 480 TFLOPS ÷ 1.6 TB/s |
| **单卡 decode 天花板** | **29.6 tok/s** | 1.6 TB/s ÷ 54 GB |

> 计算强度比 ridge point 低 300 倍 → **decode 是彻底的访存受限**。
> 优化只有两条路：**少读字节**，或**把带宽用得更满**。不存在"提升算力利用率"这一选项。

KV cache 侧（只有 16 层全注意力、4 个 KV head，意外地省）：

| 项 | 值 |
|---|---|
| 每 token 每层 | 4 KB |
| 16 层合计 | **64 KB/token** |
| 262K 满上下文 | 17.2 GB |

---

## 4. 当前进度

| 阶段 | 状态 |
|---|---|
| Stage 0 环境底座 | 完成（SCNet 容器 + 镜像 + 代理 + 模型克隆） |
| Stage 1 跑通 | 完成（服务可用，输出语义正确） |
| **Stage 2 度量** | **进行中** |
| Stage 3 换算子后端 | 未开始 |
| Stage 4 手写 GEMV | 未开始 |
| Stage 5 系统级调优 | 未开始 |

### 基线数据

| 编号 | 配置 | decode tok/s | 相对天花板 | 备注 |
|---|---|---|---|---|
| B0 | `--enforce-eager` + `Perf=manual` | 4.8 | 16% | 初始状态 |
| B1 | `--enforce-eager` + `Perf=high` | **9.4** | **32%** | 拉高频给 **1.96×** |
| B2 | 开 CUDA Graph + torch.compile | 待测 | — | 预期 15~20 |

实验台账见 [`bench/baseline.md`](bench/baseline.md)。

---

## 5. 目录结构

```
.
├── README.md                  # 本文件
├── bench/
│   ├── bench.py               # 标准压测脚本（3 场景 × 3 次取中位数）
│   ├── baseline.md            # 实验台账
│   └── B*_*.csv               # 各轮基线结果
├── scripts/
│   ├── env.sh                 # 环境变量（代理需自行填）
│   ├── serve.sh               # 服务管理 start|stop|logs|status|wait
│   └── sync.sh                # 本地 → 容器同步 pack|push|pull
├── tools/
│   └── check_env.py           # 环境自检（含带宽 microbench + roofline 速算）
└── docs/
    └── env.md                 # 环境记录与踩坑
```

---

## 6. 快速开始

### 本地（Windows / Git Bash）

```bash
bash scripts/sync.sh push      # 同步到容器
```

### 容器内

```bash
source scripts/env.sh          # 设环境变量
bash scripts/serve.sh          # 起服务（后台）
bash scripts/serve.sh logs     # 看日志
bash scripts/serve.sh stop     # 停服务
python bench/bench.py bench/B2_graph.csv
```

---

## 7. 关键发现（会持续追加）

1. **`Perf=manual` 让卡跑在动态降频档** —— `hy-smi --setperflevel high` 一步带来 **1.96×**，
   比后面任何算子优化都划算。**先看硬件状态，再谈算法。**
2. **`--enforce-eager` 会同时关掉 torch.compile 和 CUDA Graph** —— 日志明确写
   `mode=NONE, cudagraph_mode=NONE`。27B 每 token 几千次 kernel launch，全靠 Python 逐个发。
3. **多模态模型 `profile_run` 会造虚假视频输入** —— Qwen3.5 是 `ForConditionalGeneration`，
   默认 profile 造出 229384 token 的假视频，超过 vision encoder 的 131072 上限直接崩，
   而报错只显示 `Engine core initialization failed`。解法：`--limit-mm-per-prompt '{"image":0,"video":0}'`。
4. **das 版 vLLM 的 `torchXXX` 后缀是硬约束** —— `torch290` 的包不能装在 torch 2.10 上，
   反之亦然。版本链：`PyTorch 版本 → torch+das 版本 → vllm 的 torchXXX 后缀`。

---

## 8. 致谢

环境与镜像来自 SCNet 超算互联网 / 光合开发者社区。
