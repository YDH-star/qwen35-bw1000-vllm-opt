# 性能基准与优化记录

> 配套文件：[`experiments.md`](../experiments.md) 记录实验过程与判据，
> 本文记录**测量方法、原始数据与瓶颈分析**。

---

## 1. 测试方法

### 1.1 环境

| 项 | 值 |
|---|---|
| 加速卡 | 海光 BW1000 × 1（`gfx936`，64 GB HBM2E，标称 1.6 TB/s） |
| 显存实测容量 | 65520 MiB（63.98 GiB） |
| CPU / 内存 | 15 核 / 59 GB（1/8 节点，**非独占**） |
| 软件栈 | DTK 26.04 / PyTorch 2.10.0+das / vLLM 0.18.1 |

**环境非独占是本项目所有数据的最大噪声源。** 同一配置连续测量，耗时波动可达 5–8%。

### 1.2 固定 workload

`bench/bench.py` 中定义三个场景，全程不变：

| 场景 | 输入 | 输出上限 | 目的 |
|---|---|---|---|
| `decode_256` | 短 prompt（约 20 token） | 256 | 压纯 decode |
| `decode_512` | 短 prompt | 512 | 压长 decode，摊薄首 token 开销 |
| `prefill_2k` | 长 prompt（约 2000 token） | 64 | 压 prefill |

固定 `temperature=0`、`chat_template_kwargs.enable_thinking=false`
—— 后者很关键，Qwen3.5 默认开 thinking，不关的话输出长度不受控，tok/s 无法比较。

### 1.3 指标定义

| 指标 | 定义 | 说明 |
|---|---|---|
| 端到端耗时 | 从发请求到收到完整响应 | 含 prefill + decode + 调度开销 |
| **tok/s** | `completion_tokens ÷ 端到端耗时` | **含 prefill**，非纯 decode 速率 |
| **带宽利用率** | `(权重字节 / 每 token 耗时) ÷ 峰值带宽` | 衡量"读权重的效率" |
| TPOT | 每输出 token 时间 | 需要流式接口，当前未采集 |

> ⚠️ **带宽利用率目前按标称 1600 GB/s 计算**。实测峰值待 `tools/check_env.py`
> 的 microbench 补齐后替换 —— 实测值通常只有标称的 75–85%，
> 届时该指标会相应上修，属于口径修正而非性能变化。

### 1.4 测量流程

1. 服务稳定后**先预热**：发 2 次请求丢弃
2. 每个场景连续跑 3 次，取**中位数**
3. 方差 > 5% 标记 `⚠️`，必要时重测
4. 全程同一容器、同一时段，避免跨会话比较

---

## 2. 硬件基准

### 2.1 频率状态

```bash
hy-smi --showclocks
```

| 时钟 | 值 | 说明 |
|---|---|---|
| `fclk` | 1390 MHz | 前端时钟，固定 |
| `mclk` | **1800 MHz** | 显存时钟，决定带宽上限 |
| `sclk` | **1500 MHz (level 10)** | 核心时钟，最高档 |
| `socclk` | 1079 MHz | SoC |
| `pcie` | 32.0 GT/s, x16 | PCIe 4.0 |

**关键发现**：`Perf` 字段初始为 `manual`，虽然 `sclk` 已在最高 level，
但策略允许随负载降频。执行 `hy-smi --setperflevel high` 后频率锁定，吞吐翻倍。

### 2.2 显存带宽（已实测）

| 项 | 值 |
|---|---|
| 标称带宽 | 1600 GB/s |
| **copy 双向** | **1346.0 GB/s** ← **% of peak 的分母** |
| read 单向 | 1245.9 GB/s（`torch.sum` 的归约开销导致低估，不采用） |
| 达成率 | **84.1%**（copy / 标称） |
| 测量方法 | `tools/check_env.py`：512 MB 张量 copy / sum，预热 3 次后跑 20 次取均值 |

**为什么必须实测**：按标称 1600 算，decode 天花板是 29.6 tok/s；
按实测 1346 算，只有 **24.9 tok/s**。两者差 19%，会让所有百分比系统性失真。

**为什么用 copy 而不是 read**：`lm_head`（248320×5120）的 GEMM 实测跑到 1339 GB/s，
`gate_up` M=2 跑到 1300 GB/s —— 真实计算能达到的水平远超 read bench 的 1246，
说明 read 那个数被 `torch.sum` 的归约拖低了。copy 双向 1346 才是本机的可达上限。

> **口径修正记录（2026-12-07）**：早期版本误用 read 单向 1246 做分母，
> 使所有带宽利用率虚高约 8%（如 B2 的 56.4% 曾报成 61.3%，B3e 的 71.3% 曾报成 77.0%）。
> 已全面重算，涉及 README / experiments / REPORT / runs 共 45 处。

本项目后续所有「带宽利用率」一律以 **1346 GB/s** 为分母。

---

## 3. 优化记录

### 3.1 分档总览

| 档 | 改动 | decode tok/s | 带宽利用率 | 相对基线 |
|---|---|---|---|---|
| — | Baseline（`Perf=manual` + eager） | 4.8 | 19.2% | 1.00× |
| 1 | `hy-smi --setperflevel high` | **9.4** | **37.5%** | **1.96×** |
| 2 | 去 eager + CUDA Graph | 14.2 | 56.4% | 2.96× |
| 3 | `gate_up` custom op pad | 17.9 | 71.3% | 3.72× |
| 4 | 推广到 `in_proj` + `qkv` | **21.1** | **84.1%** | **4.39×** |
| 3 | `gate_up` custom op pad | **17.9** | **71.3%** | **3.72×** |

### 3.2 第一档：频率策略（已采纳）

**改动**：一条命令，服务无需重启。

```bash
hy-smi --setperflevel high
```

**数据**：

| 测量项 | manual | high | 变化 |
|---|---|---|---|
| 256 token 耗时 | 53.24 s | **27.23 s** | −48.9% |
| tok/s | 4.8 | **9.4** | +95.8% |
| 每 token 耗时 | 208 ms | **106 ms** | −49.0% |
| 每 token 读字节 | 54 GB | 54 GB | 不变 |
| 有效带宽 | 260 GB/s | **509 GB/s** | +95.8% |
| 带宽利用率（÷1346 GB/s） | 19.2% | **37.5%** | +18.3 pt |

**机制**：`manual` 模式允许动态降频。decode 是持续均匀的访存负载，没有计算间隙可以让
频率回升，因此全程跑在降频状态。锁定 `high` 后带宽达成率翻倍。

这一档单独列出来，是因为它改变的不只是数字。如果跳过它直接去调 kernel，
之后测出来的差异里都混着频率抖动，分不清是改动带来的还是卡在降频。

### 3.3 第二档：图执行（已采纳）

**改动**：去掉 `--enforce-eager`，开启 torch.compile 与 CUDA Graph。

```bash
--compilation-config '{"cudagraph_mode":"piecewise","cudagraph_capture_sizes":[1,2,4,8]}'
```

两个参数缺一不可：`cudagraph_mode` 不写默认是 `NONE`，此时 `capture_sizes` 空转。
限制捕获尺寸是因为默认会捕获几十种 batch size，启动多花 10 分钟以上；
单卡低并发只需 1/2/4/8 四档。

**数据**：

| 场景 | B1（eager） | **B2（图执行）** | 变化 |
|---|---|---|---|
| decode_256 | 27.23 s | **18.10 s** | −33.5% |
| decode_512 | 54.24 s | **36.03 s** | −33.6% |
| prefill_2k | 7.00 s | **4.76 s** | −32.0% |

| 项 | B1 | B2 | 变化 |
|---|---|---|---|
| 每 token 耗时 | 106 ms | **70.4 ms** | −36 ms |
| tok/s | 9.4 | **14.2** | +51% |
| 有效带宽 | 509 GB/s | **767 GB/s** | +51% |
| 带宽利用率 | 37.5% | **56.4%** | +20.7 pt |

**机制**：27B × 64 层，decode 每 token 要发起数千次 kernel launch。eager 模式下每次
launch 都由 Python 逐个发出，累计约 36 ms；图执行把这批 kernel 一次性录制再重放，
这部分开销基本消失。

**剩余差距**：70.4 ms vs 理论下限 43.3 ms，还有约 27 ms。这部分不在调度层，
要用 profiler 看算子内部效率（见 §4.3）。

---

### 3.4 第三档：gate_up 的 custom op pad（已采纳）

**改动**：`gate_up`（34816×5120，占 44.5% 权重字节）在 M=1 时把输入复制成 2 行，
让 rocBLAS 从专用 GEMV 分支切回 GEMM 分支，算完丢掉第二行。

```python
@custom_op("qwen35::pad_gemv", mutates_args=())
def _pad_gemv_op(x, w, bias):
    if x.shape[0] != 1:
        return F.linear(x, w, bias)
    x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
    x2[0:1].copy_(x); x2[1:].zero_()
    return F.linear(x2, w, bias)[0:1]
```

**数据**：

| 场景 | B2（graph） | **B3e（graph + pad）** | 变化 |
|---|---|---|---|
| decode_256 | 18.10 s / 14.14 tok/s | **14.34 s / 17.86 tok/s** | +26.3% |
| decode_512 | 36.03 s / 14.21 tok/s | **28.53 s / 17.94 tok/s** | +26.2% |
| prefill_2k | 4.76 s | **3.84 s** | −19.3% |

| 项 | B2 | B3e |
|---|---|---|
| 每 token 耗时 | 70.4 ms | **56.0 ms** |
| 有效带宽 | 763 GB/s | **959 GB/s** |
| 带宽利用率 | 56.4% | **71.3%** |

**机制**：单次 `gate_up` 从 0.510 ms 降到 0.286 ms（56.1% → 100.1% of peak），
64 层累计省 14.4 ms/token。预测值 13.9 ms，误差 3.6%。

**为什么必须用 `custom_op`**：vLLM 的 `compilation_config` 含
`dynamic_shapes_config.evaluate_guards=False`，Dynamo 编译一次后不再检查形状假设。
AOT compile 发生在 `profile_run` 里、喂的是 prefill 尺寸的假输入，普通 Python 分支
`if x.shape[0] == 1` 会在编译期被判成 False 并永久固化。`custom_op` 是黑盒，
内部条件在运行时求值；CUDA Graph 按 `capture_sizes` 分别捕获，M=1 那份自然录到 pad 路径。

**剩余差距**：56.0 ms vs 理论下限 43.3 ms，还有约 12.7 ms，对应带宽利用率 85% → 19.7 tok/s。
主要落在逐元素算子上（E06 的 30%，插桩放大后真实 15~20%）。

---

### 3.5 第四档：把 pad 推广到 in_proj 和 qkv（已采纳）

**怎么找到的**：E11 用 `gemv_bench --quick` 把 E07 普查出的六个 M=1 GEMM 全测了一遍
（每个只跑 M=1/2/4，几秒出结果）：

| shape | 字节占比 | M=1 | M=2 | 比值 |
|---|---|---|---|---|
| gate_up 34816×5120 | 44.5% | 57.5% | 104.4% | 1.82× |
| down 5120×17408 | 22.3% | 95.0% | 95.7% | 1.01× |
| **in_proj 16384×5120** | 15.7% | **56.3%** | **100.7%** | **1.79×** |
| o_proj 5120×6144 | 7.9% | 99.4% | 99.3% | 1.00× |
| lm_head 248320×5120 | 5.0% | 107.5% | 107.2% | 1.00× |
| **qkv 14336×5120** | 4.6% | **50.4%** | **100.6%** | **2.00×** |

**六个里三个中招，另外三个本来就跑在快路径上。** 慢分支与 shape 有关，不是所有
M=1 GEMM 都有问题 —— 这一条如果不实测，很容易误以为"所有层都能 pad"或"pad 只是巧合"。

**数据**：

| 场景 | B3e | **B3f** | 变化 |
|---|---|---|---|
| decode_256 | 14.34 s / 17.86 tok/s | **12.15 s / 21.07 tok/s** | +17.9% |
| decode_512 | 28.53 s / 17.94 tok/s | **24.18 s / 21.17 tok/s** | +18.0% |
| prefill_2k | 3.84 s | **3.26 s** | −15.1% |

| 项 | B3e | B3f |
|---|---|---|
| 每 token 耗时 | 56.0 ms | **47.5 ms** |
| 有效带宽 | 960 GB/s | **1132 GB/s** |
| 带宽利用率 | 71.3% | **84.1%** |

**预测省 6.9 ms，实测省 8.5 ms。** 比预期更好，因为 prefill 也快了 15%
（M=1005 不走 pad，可能是图捕获的 buffer 布局变化带来的副作用）。

**副作用**：`GPU KV cache size` 从 29,792 降到 21,952 token。三个目标层每个 capture size
都要一块静态 buffer，被 graph pool 留住。单请求吞吐不受影响，但 8 并发跑不满。

---

## 4. 瓶颈分析

### 4.1 Roofline 定位

| 项 | 数值 |
|---|---|
| 权重体积 | 54 GB（50.3 GiB） |
| 每 token 计算量 | 54 GFLOP |
| **计算强度** | **1.0 FLOP/byte** |
| 卡算力 / 带宽 | 480 TFLOPS / 1.6 TB/s |
| **Ridge point** | **300 FLOP/byte** |

计算强度比 ridge point 低 **300 倍**。结论：**算力完全不是瓶颈，任何"提高 FLOPS 利用率"
的方向都是错的**。优化空间只有两条：减少读字节、提高带宽达成率。

### 4.2 当前差距的构成

当前 47.5 ms/token，理想值 53.7 GB ÷ 1346 GB/s = 39.9 ms/token。

差距 ≈ 27 ms，可能来源（按怀疑强度排序）：

| 来源 | 估算 | 状态 |
|---|---|---|
| kernel launch 开销（eager 模式） | 数十 ms | **E02 正在验证** |
| 有效带宽未达峰值（37.5% → 75% 才算健康） | 数十 ms | 依赖 E02 结果 |
| 逐元素算子（RMSNorm / SiLU / 残差） | 未知 | 待 profiler |
| 线性注意力层的 recurrent update | 未知 | 待 profiler |

> 注意：33.8 ms 是**理论下限**，实际可达约 45–55 ms（对应 20–26 tok/s）。
> 不能用「还差 3 倍」这样的表述，那是把物理极限当成工程目标。

### 4.3 算子耗时分解（已实测）

工具：DTK 自带的 `hipprof`（`torch.profiler` 在 DCU 上抓不到 kernel，见 `env.md` 7.10）。

```bash
hipprof --hip-trace --stats -o logs/hipprof/hipprof \
  python tools/profile_offline.py --out logs/profile --rounds 10 --no-torch-prof
```

10 轮 decode（每轮 64 token），98 种 kernel，总耗时 83.7 s。

![decode 阶段算子耗时分布](images/kernel_breakdown.svg)

| 类别 | 占比 | 说明 |
|---|---|---|
| **GEMM（rocBLAS）** | **≈ 65%** | 4 个 tile 变体合计 |
| **逐元素 / 融合算子** | **≈ 30%** | `vectorized_elementwise` 27.2% 为主 |
| **线性注意力** | **≈ 3%** | chunk + recurrent + conv1d |
| 其他 | ≈ 2% | memcpy、规约 |

**GEMM 的 tile 分布**（关键）：

| kernel | tile | 占比 | 调用次数 |
|---|---|---|---|
| `MT64x32x32` | 64×32 | 43.9% | 91,952 |
| `MT32x16x4` | **32×16** | 14.7% | 107,264 |
| `MT128x32x32` | 128×32 | 3.6% | 13,136 |
| `MT256x256x16` | 256×256 | 1.1% | 128（prefill） |

decode 时 M=1，却使用 32×16 及以上的 tile —— 行方向利用率只有 1/32 到 1/64。
**这是 `MT32x16x4` 那 14.7% 的直接成因，也是 Stage 4 手写 GEMV 的靶子。**

**三个结论**：

1. 线性注意力仅 3%，E04 假设证伪，排除
2. GEMM 65% 且 tile 偏大，手写 GEMV 有明确空间
3. 逐元素 30%（被插桩放大，真实约 15–20%），是算子融合的靶子

> ⚠️ **数据口径**：hipprof 是插桩采集，每个 kernel 都有 begin/end 记录开销，
> **小 kernel 被高估得最厉害**（`vectorized_elementwise` 平均 254 µs，明显偏离实际）。
> 因此：**占比的相对关系可信，绝对耗时不可信**。

---

## 5. 优化项状态

**已完成**

| 项 | 实测收益 |
|---|---|
| 频率策略（`hy-smi --setperflevel high`） | 4.8 → 9.4 tok/s（1.96×） |
| 去 eager + CUDA Graph | 9.4 → 14.2 tok/s（1.51×） |
| `gate_up` custom op pad | 14.2 → 17.9 tok/s（1.26×），带宽 56.4% → 71.3% |
| 推广到 `in_proj` + `qkv` | 17.9 → 21.1 tok/s（1.18×），带宽 71.3% → **84.1%** |
| 实测峰值带宽 + 口径修正 | 1346 GB/s（copy 双向），重算全部百分比 |
| 线性注意力实现（48 层） | 已排除：仅占 3%，不值得投入 |

**待做**

| 优先 | 项 | 预期收益 | 依据 |
|---|---|---|---|
| **P0** | 逐元素算子（真实 13–16%，E06 的 30% 被插桩放大） | 省一半约 3 ms | E06 + 一致性检验 |
| P1 | attention 后端（16 层） | < 5%（层数少，上限低） | 推算 |
| P2 | 投机解码（`Qwen3_5MTP`） | 30–80%（带宽受限场景收益大） | registry 已确认可用 |
| P3 | KV cache 2.19 万 token 的成因量化 | 影响并发，不影响单请求 | custom_op 的静态 buffer |

---

## 6. 记录规范

1. **每档优化必须能单独关闭**并复测，保证收益可归因
2. **不能混算口径**：单请求延迟与多并发吞吐是不同指标，不放在同一张表比较
3. **验证改进内容与真实提升的比值**：重测 >20% 先怀疑环境变化，再怀疑改动
4. 所有数据附测量时间与环境快照（`hy-smi` 输出）
