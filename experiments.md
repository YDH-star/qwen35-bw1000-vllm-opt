# 实验记录

> 规则：一次只改一个变量；每项跑 3 次取中位数；方差 > 5% 标记 ⚠️（共享节点邻居干扰）。
> 每条实验按 **假设 → 判据 → 方法 → 结果 → 结论** 记录，结论必须明确「采纳 / 不采纳」。

## 索引

| ID | 日期 | 假设 | 结论 |
|---|---|---|---|
| [E01](#e01--卡的频率策略是否限制带宽) | 12-02 | 卡的动态降频策略限制可用带宽 | **✅ 采纳**，1.96× |
| [E02](#e02--enforce-eager-的-launch-开销) | 待测 | kernel launch 开销是次因 | 进行中 |
| [E03](#e03--全注意力后端对比) | 计划 | attention 后端影响 16 层全注意力 | 计划 |
| [E04](#e04--线性注意力实现对比) | 计划 | 48 层线性注意力是更大的瓶颈 | 计划 |
| [E05](#e05--手写-split-k-gemv) | 计划 | 手写 GEMV 能逼近 85% of peak BW | 计划 |

固定 workload：`bench/bench.py`，三场景（decode_256 / decode_512 / prefill_2k），
`temperature=0`、`enable_thinking=false`，保证输出长度可复现。

---

## E01 · 卡的频率策略是否限制带宽

### 假设

decode 是纯访存受限（计算强度 1 FLOP/byte），若卡工作在降频档，带宽按比例下降，
吞吐随之下降。国产卡首次上电常默认 `manual` 性能模式，不随负载升频。

### 判据

- `hy-smi` 的 `Perf` 字段非 `auto/high`
- 修改频率策略后吞吐变化 **> 20%** 则采纳；< 5% 则为此假设不成立

### 方法

对照组不做任何改动，实验组执行 `hy-smi --setperflevel high`。
**服务不重启** —— 避免引入「重新加载权重」这个额外变量，只改硬件状态。

### 结果

| 项 | manual（对照） | high（实验） | 变化 |
|---|---|---|---|
| 256 token 端到端耗时 | 53.24 s | **27.23 s** | −48.9% |
| decode 吞吐 | 4.8 tok/s | **9.4 tok/s** | **1.96×** |
| 带宽利用率 | 16% | **32%** | +16 pt |
| AvgPwr（空载） | 82 W | 82 W | 不变 |
| PwrCap | 1000 W | 1000 W | 不变 |
| mclk | 1800 MHz | 1800 MHz | 不变 |
| sclk | 1500 MHz (level 10) | 1500 MHz (level 10) | 不变 |

### 结论

**采纳。**

关键观察：**频率档位本身没有变化** —— `sclk` 改前改后都是 1500 MHz（最高 level 10），
`mclk` 都是 1800 MHz。变的只是「是否允许动态降频」。

`manual` 模式下频率随负载波动回落，而 decode 是持续、均匀的访存负载，
对频率抖动最敏感；锁在高档后带宽利用率从 16% 翻到 32%。

**这条实验的价值不在 1.96× 本身，而在它确立了优化顺序：**
先确认硬件实际工作状态，再谈算法。否则后面所有算子优化的收益都会被频率波动掩盖，
测出来的"提升"也无法归因。

---

## E02 · `--enforce-eager` 的 launch 开销

### 假设

排查阶段开启的 `--enforce-eager` 会同时禁用 `torch.compile` 与 CUDA Graph：

```
Enforce eager set, disabling torch.compile and CUDAGraphs
compilation_config: mode=NONE, cudagraph_mode=NONE
```

27B 模型每生成一个 token 需发起数千次 kernel launch，全部由 Python 逐个发出。
这部分开销在 decode 阶段占比可观。

### 判据

去掉 `--enforce-eager` 并开启图捕获后：

- 吞吐提升 **> 30%** → 采纳，launch 开销确认为次因
- 提升 < 10% → 说明瓶颈在别处（转向 E03/E04）

### 方法

```bash
bash scripts/serve.sh start graph     # 去掉 eager，加 cudagraph_capture_sizes=[1,2,4,8]
bash scripts/serve.sh wait
python bench/bench.py bench/B2_graph.csv
```

其余参数（TP、max-model-len、gpu-mem-util、max-num-seqs）**全部保持不变**。

### 结果

状态：**进行中**（首次启动需额外 5～10 分钟图捕获）

| 项 | E01 后 | E02 预期 | E02 实测 |
|---|---|---|---|
| decode 吞吐 | 9.4 tok/s | 15～20 tok/s | — |
| 首次启动耗时 | 约 17 min | 约 25 min | — |

### 结论

待填。

---

## E03 · 全注意力后端对比

### 假设

模型只有 16 层门控全注意力，attention 后端（FlashAttention / Triton unified attention）
的差异对总耗时影响有限，但 `head_dim=256` 可能不被所有后端支持，选错会 fallback 到慢路径。

### 判据

不同后端之间 TPOT 差异 **> 5%** 则采纳最优；否则保持默认。

### 方法

控制变量法，切换 `VLLM_ATTENTION_BACKEND` 枚举值，其余不变。
**枚举值以实际安装版本源码为准**（`grep -r "VLLM_ATTENTION_BACKEND" vllm/`），不照抄文档。

### 结果 / 结论

待测。

---

## E04 · 线性注意力实现对比

### 假设

48 层 Gated DeltaNet 的 `causal_conv1d` + `chunk_gated_delta_rule` 是**本模型独有的瓶颈**，
层数是全注意力的 3 倍。其实现选择（das 专用 kernel vs 通用 fallback）对 decode 影响
应显著大于 attention 后端。

### 判据

不同实现之间 TPOT 差异 **> 15%** 则值得专门优化。

### 方法

1. 先确认当前走的是哪条实现路径（日志 + `torch.profiler` 抓算子名）
2. 对比 das 专用 kernel 与框架 fallback 两条路径
3. 若差异显著，考虑为 `chunk_gated_delta_rule` 单独写 Triton 实现

### 结果 / 结论

待测。

---

## E05 · 手写 split-K GEMV

### 假设

decode 阶段 M=1 的 GEMV 是纯带宽受限，通用库（rocBLAS/Tensile）的 tile 策略在 M=1 时
行方向严重浪费，实测带宽达成率通常只有 50～65%。手写 split-K 实现可逼近 85%。

### 判据

- 单算子带宽达成率 **≥ 85% of peak** → 采纳
- 端到端吞吐提升 **≥ 10%** → 值得维护

### 方法

三级递进：

1. **Triton 版**：验证 split-K + 分块策略的正确性与收益方向
2. **HIP/C++ 版**：向量化访存（128-bit）、LDS 复用、wave 内规约、occupancy 调优
   - 注意 DCU 的 **wavefront size 是 64**（非 NVIDIA 的 32）
3. **融合 epilogue**：`RMSNorm → GEMV → bias/residual → SiLU*Mul` 串成更少 kernel

靶子按收益排序：

| 优先 | kernel | shape |
|---|---|---|
| P0 | `down_proj` GEMV | M=1, N=5120, K=17408 |
| P0 | `gate_proj` + `up_proj` 融合 | M=1, N=17408, K=5120 ×2 |
| P1 | `qkv_proj` | M=1, N=(24+4+4)×256, K=5120 |

**必须给出 M=1..64 的完整扫描曲线并解释转折点** —— M 增大后手写实现大概率输给通用库，
诚实呈现这个交叉点比假装全程领先有价值。

### 结果 / 结论

待做。

---

## 附：数据可信度说明

1. **环境非独占**：1/8 共享节点（15 核 / 59 GB），存在邻居干扰。所有数据跑 3 次取中位数，
   方差超 5% 作废重测。
2. **权重加载波动**：同一模型两次加载分别为 1290 s / 988 s（页缓存命中差异），
   与推理性能无关，单独统计。
3. **无法复现的数据不记录**：任何只测过一次的数字都标注为「单次」，不作为结论依据。
