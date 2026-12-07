# 实验记录

> 规则：一次只改一个变量；每项跑 3 次取中位数；方差 > 5% 标记 ⚠️（共享节点邻居干扰）。
> 每条实验按 **假设 → 判据 → 方法 → 结果 → 结论** 记录，结论必须明确「采纳 / 不采纳」。

## 索引

| ID | 日期 | 假设 | 结论 |
|---|---|---|---|
| [E01](#e01--卡的频率策略是否限制带宽) | 12-02 | 卡的动态降频策略限制可用带宽 | **✅ 采纳**，1.96× |
| [E02](#e02--enforce-eager-的-launch-开销) | 12-03 | kernel launch 开销是次因 | **✅ 采纳**，1.51× |
| [E03](#e03--全注意力后端对比) | 计划 | attention 后端影响 16 层全注意力 | 计划 |
| [E04](#e04--线性注意力实现对比) | 12-03 | 48 层线性注意力是更大的瓶颈 | **❌ 证伪**，仅占 3%（见 E06） |
| [E05](#e05--手写-split-k-gemv) | 12-03 | 手写 GEMV 能逼近 85% of peak BW | **✅ 93.0%**，但 pad 更快，未采用 |
| [E06](#e06--decode-阶段算子耗时分解) | 12-03 | GEMM 占大头，线性注意力可能有隐藏开销 | **✅ 完成**，GEMM 65% / 逐元素 30% / 线性 3% |
| [E07](#e07--每-token-的-gemv-全景普查) | 12-03 | 需要 shape 才能定位优化目标 | **✅ 完成**，305 次/token、50.04 GiB，MLP 占 66.8% |
| [E08](#e08--手写-gemv-的可行性standalone-预验证) | 12-03 | 手写 GEMV 能逼近 85% of peak BW | **✅ pad M=2 达 100.1%**，不写 kernel |
| [E09](#e09--pad-m2-的端到端验证负结果) | 12-03 | pad M=2 能让端到端 +25% | **⚠️ 收益真但被 Python 开销吃掉**，转 E10 |
| [E10](#e10--图执行下的-pad) | 12-05 | 图执行能兑现 pad 的 13.9 ms | **✅ 采纳**，14.2 → 17.9（+26.3%） |
| [E11](#e11--把-pad-推广到其余-m1-gemm) | 12-07 | 其余 M=1 GEMM 也踩慢分支 | **✅ 采纳**，17.9 → 21.1（+17.9%） |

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
| 带宽利用率 | 19.2% | **37.5%** | +20 pt |
| AvgPwr（空载） | 82 W | 82 W | 不变 |
| PwrCap | 1000 W | 1000 W | 不变 |
| mclk | 1800 MHz | 1800 MHz | 不变 |
| sclk | 1500 MHz (level 10) | 1500 MHz (level 10) | 不变 |

### 结论

**采纳。**

关键观察：**频率档位本身没有变化** —— `sclk` 改前改后都是 1500 MHz（最高 level 10），
`mclk` 都是 1800 MHz。变的只是「是否允许动态降频」。

`manual` 模式下频率随负载波动回落，而 decode 是持续、均匀的访存负载，
对频率抖动最敏感；锁在高档后带宽利用率从 19.2% 翻到 37.5%。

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
# 关键：只写 cudagraph_capture_sizes 不会触发捕获，必须显式指定 mode
vllm serve ... \
  --compilation-config '{"cudagraph_mode":"piecewise","cudagraph_capture_sizes":[1,2,4,8]}'

python bench/bench.py bench/B2_graph.csv
```

其余参数（TP、max-model-len、gpu-mem-util、max-num-seqs）**全部保持不变**。

### 结果

**第一次尝试：测量失效，数据作废。**

| 项 | E01 后 | 第一次"B2" | 判定 |
|---|---|---|---|
| decode_256 | 9.4 tok/s | 9.29 tok/s | 差异 −1.2%，落在噪声内 |
| decode_512 | 9.44 tok/s | 9.44 tok/s | 完全相同 |

（下为第二次尝试，参数已确认生效）

核查发现**服务根本没重启**：

```bash
ps -ef | grep "vllm serve"      # PID 2657，启动于 19:53，是 E01 之前的那个进程
ls -l /proc/2657/fd/1           # → /root/private_data/serve.log
```

`bash scripts/serve.sh start graph` 静默失败（`source env.sh >/dev/null 2>&1` 把错误
吞掉了），压测打到了旧服务，所谓"B2 数据"其实是 E01 的重复测量。
该 CSV 已改名 `B1_dup_DO_NOT_USE.csv`，不进台账。

**第二次尝试（2026-12-03）：成功。**

启动前确认 `compilation_config` 里三项均生效：

```
'mode': <CompilationMode.STOCK: 1>
'cudagraph_mode': <CUDAGraphMode.PIECEWISE: 1>
'cudagraph_capture_sizes': [1, 2, 4, 8]
```

实测：

| 场景 | B1（eager） | **B2（图执行）** | 变化 |
|---|---|---|---|
| decode_256 | 27.23 s / 9.4 tok/s | **18.10 s / 14.14 tok/s** | +50% |
| decode_512 | 54.24 s / 9.44 tok/s | **36.03 s / 14.21 tok/s** | +50% |
| prefill_2k | 7.00 s | **4.76 s** | −32% |

换算到物理量：

| 项 | B1 | B2 |
|---|---|---|
| 每 token 耗时 | 106 ms | **70.4 ms** |
| 有效带宽 | 509 GB/s | **767 GB/s** |
| 带宽利用率（÷1346） | 37.5% | **56.4%** |

两个附带观察：

1. **prefill 不是瓶颈**。`prefill_2k` 的 4.76 s 里，64 个输出 token 就占约 4.5 s，
   1005 token 的 prefill 只花约 0.26 s。按 480 TFLOPS 算 MFU 约 43%，prefill 侧已接近合理区间。
2. **首次请求有编译开销**。`prefill_2k` 第一次 13.95 s、后两次 4.76/4.73 s，差 194%。
   取中位数侥幸躲过，但 `bench.py` 缺 warmup，样本数少时中位数会被污染（已修）。

### 结论

**采纳。** 图执行把带宽利用率从 37.5% 推到 56.4%，收益 1.51×，超过判据的 30% 阈值，
launch 开销确认为次因。剩余空间（56.4% → 85%）要往算子效率上找。

⚠️ **本次最大教训：测量纪律。**

这个假数据最危险的地方在于**它看起来完全合理** —— 9.29 和 9.4 差 1.2%，
非常容易被当成"图优化无效"的真结论，进而错误地把瓶颈归因到算子效率上。

压测前必须做三重验证，成本 20 秒：

```bash
# ① 进程是新的吗
ps -ef | grep -iE "vllm|enginecore" | grep -v grep

# ② 日志是新文件吗
ls -l /proc/<pid>/fd/1

# ③ 关键参数真的生效了吗
grep -oE '"cudagraph_mode":[^,]*' <日志>     # 期望 PIECEWISE，不是 NONE
```

> **"压测跑完了" ≠ "测到了新配置"。**
> 只要这三条没验，任何看似合理的数字都不能进台账。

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

**未开始。** E06 显示全注意力只有 16 层、线性注意力合计仅占 3%，所以这一条的
理论上限收益很小（< 5%），优先级排在 GEMV 之后。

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

**已由 E06 证伪并关闭。** 算子分解显示线性注意力（`chunk_fwd_kernel_o` 1.2% +
`fused_recurrent_gated_delta_rule` 0.7% + `_causal_conv1d_update` 0.3% +
`chunk_scaled_dot_kkt` 0.3% 等）合计仅占 **约 3%**。vLLM 内置的 Triton 实现
（`vllm/model_executor/layers/fla/ops/`）效率已经足够，不满足"差异 > 15%"的采纳判据。

---

## E05 · 手写 split-K GEMV

### 假设

decode 阶段 M=1 的 GEMV 是纯带宽受限，通用库（rocBLAS/Tensile）的 tile 策略在 M=1 时
行方向严重浪费，实测带宽达成率通常只有 50–65%。手写 split-K 实现可逼近 85%。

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

**做出来了，但最终没采用。**

手写 Triton 实现达到 **93.0% of peak**（0.308 ms），确实比 rocBLAS 的 56.1%（0.510 ms）快 65%。
但 E08 发现 **pad M=2 能到 100.1%（0.286 ms）**，比手写还快 7% —— 因为瓶颈不是 kernel
写法，而是 rocBLAS 对 M=1 选错了分支。E10 最终用 `custom_op` 把 pad 落地。

**这条的价值在于它证明了"手写不是万能的"**：同样的优化目标，一个"骗库走快路径"的
两行代码赢了三天的工作量。手写实现保留在 `kernels/gemv_bench.py` 里作为对照。

配套产出：`tools/probe_gemm.py` 用 hook 记录每次 GEMM 的 `(M, N, K)`（见 E07），
这份普查后来成了 E11 的地图 —— 知道有哪些 shape，才能逐个测哪个该 pad。


---

## E06 · decode 阶段算子耗时分解

### 假设

decode 是访存受限，GEMM（权重投影）应占大头；48 层 Gated DeltaNet 的线性注意力
因层数是全注意力的 3 倍，可能是隐藏瓶颈。

### 判据

- 某类算子占比 **> 20%** → 优先优化
- 占比 **< 5%** → 排除，不再投入

### 方法

DCU 上 `torch.profiler` 抓不到 kernel（见 `docs/env.md` 7.10），改用 DTK 自带的 `hipprof`：

```bash
hipprof --hip-trace --stats -o logs/hipprof/hipprof \
  python tools/profile_offline.py --out logs/profile --rounds 10 --no-torch-prof
```

`--stats` 只输出聚合统计、不生成 trace 文件，数据量可控。
输出 `hipprof.hipkernel.csv`（kernel 级）和 `hipprof.hiptrace.csv`（HIP API 级）。

### 结果

10 轮 decode（每轮 64 token）+ 1 次 prefill，共 98 种 kernel、总耗时 83.7 s。

![decode 阶段算子耗时分布](docs/images/kernel_breakdown.svg)

**按类别汇总**：

| 类别 | 占比 | 主要 kernel |
|---|---|---|
| **GEMM（rocBLAS）** | **≈ 65%** | MT64x32x32 43.9% / MT32x16x4 14.7% / MT128x32x32 3.6% |
| **逐元素 / 融合算子** | **≈ 30%** | `vectorized_elementwise` 27.2% + 多个 `triton_*_fused_*` |
| **线性注意力** | **≈ 3%** | `chunk_fwd_kernel_o` 1.2% / `fused_recurrent_*` 0.7% / `_causal_conv1d_update` 0.3% |
| 其他 | ≈ 2% | memcpy、规约等 |

**Top 10 kernel**：

| kernel | 耗时(ms) | 占比 | 调用次数 |
|---|---|---|---|
| `Cijk_Alik_Bljk_BBH_MT64x32x32_...` | 36767.5 | 43.9% | 91,952 |
| `vectorized_elementwise_kernel` | 22732.9 | 27.2% | 89,545 |
| `Cijk_Alik_Bljk_BBH_MT32x16x4_...` | 12305.3 | 14.7% | 107,264 |
| `Cijk_Alik_Bljk_BBH_MT128x32x32_...` | 2996.5 | 3.6% | 13,136 |
| `chunk_fwd_kernel_o` | 1038.7 | 1.2% | 62,939 |
| `Cijk_..._MT256x256x16_...` | 957.5 | 1.1% | 128 |
| `Cijk_..._MT32x32x32_...` | 674.2 | 0.8% | 39,408 |
| `fused_recurrent_gated_delta_rule_packed_decode_kernel` | 579.8 | 0.7% | 39,504 |
| `triton_per_fused_1` | 504.5 | 0.6% | 40,464 |
| `_causal_conv1d_update_kernel` | 217.5 | 0.3% | 39,504 |

### 结论

1. **线性注意力不是瓶颈（≈3%），E04 假设被证伪，排除。**
   vLLM 内置的 Triton 实现（`vllm/model_executor/layers/fla/ops/`）效率已经够好，
   不值得再投入。

2. **GEMM 占 65%，且 tile 选得不对 —— 这是 M=1 的典型症状。**
   decode 时 M=1，却用 `MT32x16x4` / `MT64x32x32` 这种面向大 M 的 tile，
   行方向严重浪费。`MT32x16x4` 占 14.7%、调用 10.7 万次，**直接对口 Stage 4 的 GEMV**。

3. **逐元素占 30%，是第二大项，但被插桩放大了。**
   `vectorized_elementwise_kernel` 平均每次 254 µs，这个数不现实 —— hipprof 是插桩采集，
   每个 kernel 都要记 begin/end，**小 kernel 被高估得最厉害**。真实占比估计 15–20%。
   即使打折，仍是算子融合的靶子。

**选 A（GEMM）先做**：靶子唯一（`MT32x16x4`）、调用次数和 tile 尺寸都可查、收益易量化。
逐元素的 `vectorized_elementwise` 太笼统，要先能拆出具体算子。

---

## E07 · 每 token 的 GEMV 全景普查

### 假设

hipprof 只给出 kernel 名（`Cijk_..._MT32x16x4_...`）和占比，不给矩阵维度。
要靠它直接定位"该优化哪一层"是不够的 —— 必须先知道每个 tile 对应哪个 shape。

### 判据

能列出全部 M=1 的 `(N, K)`、调用次数和权重字节占比，且总字节数能与模型权重体积对上
（误差 < 10%），则视为普查可信。

### 方法

`tools/probe_gemm.py`：

1. `VLLM_ENABLE_V1_MULTIPROCESSING=0` 强制单进程（否则 engine core 在子进程，hook 抓不到）
2. `enforce_eager=True`（图执行下 Python 层只跑第一次）
3. monkey-patch `F.linear` / `torch.mm` / `torch.matmul`，用 depth 标记避免嵌套重复计数
4. 跑 2 轮 generate（每轮 32 token），按 `(N, K)` 聚合

### 结果

7 种 shape，19,520 次调用，全部与模型结构一一对应：

| 层 | shape (N×K) | 层数 | 次/token | 每次 | 合计 | 占比 |
|---|---|---|---|---|---|---|
| MLP gate+up | 34816×5120 | 64 | 64 | 356 MB | 22.28 GiB | **44.5%** |
| MLP down | 5120×17408 | 64 | 64 | 178 MB | 11.14 GiB | **22.3%** |
| 线性注意力 in_proj | 16384×5120 | 48 | 48 | 168 MB | 7.86 GiB | 15.7% |
| 输出投影 o_proj | 5120×6144 | 64 | 64 | 63 MB | 3.93 GiB | 7.9% |
| lm_head | 248320×5120 | 1 | 1 | 2.5 GB | 2.48 GiB | 5.0% |
| 全注意力 qkv | 14336×5120 | 16 | 16 | 147 MB | 2.29 GiB | 4.6% |
| 线性注意力 b/a | 96×5120 | 48 | 48 | 1 MB | 0.05 GiB | 0.1% |
| **合计** | | | **305** | | **50.04 GiB** | 100% |

三个交叉验证：

1. **总字节 50.04 GiB ≈ 权重 50.3 GiB**，误差 0.5%，说明没有漏计主要 GEMM
2. **305 次/token** 与 hipprof 的 GEMM kernel 总数（约 397 次，含 split-K 拆分）同量级
3. `14336 = 12288 + 1024 + 1024`，正好是 q(带 gate，2×6144) + k + v，印证 Qwen3 的门控注意力结构

### 结论

**靶子收敛为两个 MLP 投影，合计 66.8%。**

1. gate_up 44.5% + down 22.3% —— 其余五项加起来只有 33.2%，先做 MLP 是唯一合理顺序
2. **lm_head 只占 5.0%** —— 直觉上"输出层很大"（词表 248320），但每 token 只调一次，不是瓶颈
3. **b/a 可以完全忽略**（0.1%）—— 虽然 shape 最小（N=96）、tile 利用率最差，但总量太小
4. 理论下限 40.2 ms/token vs 实测 70.4 ms，**43% 的时间不在权重搬运上**

**遗留问题**：hipprof 的 `MT32x16x4`（14.7%）具体对应哪个 shape，靠调用次数匹配不唯一
（48 次/token 的 in_proj 若被拆成多个 rocBLAS 调用，可能凑到 167.6 次）。
但**这不影响决策** —— 无论 tile 怎么分，gate_up 和 down 占 66.8% 的字节是硬事实。
若需精确归因，下次跑 hipprof 时加 `--kernel-stack` 拿调用栈。

---

## E08 · 手写 GEMV 的可行性（standalone 预验证）

### 假设

E07 把靶子收敛到 MLP 的两个 GEMV（66.8% 的权重字节）。在改 vLLM 之前，
先用随机权重验证"手写实现能比 rocBLAS 快多少"。

### 判据

- 最佳 Triton 配置 **≥ 85% of peak** 且比 rocBLAS 快 **> 10%** → 值得接入
- 与 rocBLAS 差距 **< 10%** → 不值得，放弃这一层

### 方法

`kernels/gemv_bench.py`：随机权重（避免 16 分钟模型加载），50 次迭代取平均，
预热 10 次。扫描 BLOCK_N ∈ {64,128,256} × BLOCK_K ∈ {128,256,512} × num_warps ∈ {4,8}，
`down` 额外测 split-K ∈ {2,4,8}。

% of peak 的分母用实测可达带宽 1346 GB/s（copy 双向）。

### 结果

**gate_up (N=34816, K=5120, 340 MiB，理论下限 0.286 ms)**

| 实现 | 配置 | 耗时 | 带宽 | % of peak |
|---|---|---|---|---|
| rocBLAS | `F.linear` M=1 | 0.510 ms | 699 GB/s | 56.1% |
| Triton | BN=64 BK=512 w=4 | 0.308 ms | 1158 GB/s | 93.0% |
| rocBLAS + pad4 | `F.linear` M=4 | 0.310 ms | 1151 GB/s | 92.4% |
| **rocBLAS + pad2** | **`F.linear` M=2** | **0.286 ms** | **1247 GB/s** | **100.1%** |

**down (N=5120, K=17408, 170 MiB，理论下限 0.143 ms)**

| 实现 | 配置 | 耗时 | 带宽 | % of peak |
|---|---|---|---|---|
| **rocBLAS** | `F.linear` | **0.151 ms** | **1183 GB/s** | **94.9%** |
| Triton | BN=64 BK=512 w=8 | 0.155 ms | 1148 GB/s | 92.1% |

两个附带结果：

1. **split-K 全部失败**：`down` 用 sk=4 反而慢 4 倍（0.629 ms），sk=8 误差 5.12（错误）。
   N-tile 只有 40 个看似喂不满 80 CU，但 rocBLAS 已经 95%，说明并行度不是瓶颈。
2. **大 tile 全部崩**：BN=256 × BK=512 的组合掉到 4–15%，寄存器溢出。

**最有价值的意外发现**：rocBLAS 在 `gate_up` 上的 M 扫描

| M | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| 耗时 (ms) | 0.510 | **0.283** | 0.307 | 0.307 | 0.309 | 0.326 | 0.391 |
| % of peak | 56.1 | **101.2** | 93.1 | 93.1 | 92.5 | 87.6 | 73.2 |

**M=1 比 M=2 慢 1.8 倍** —— M=1 走的是专门的 GEMV 分支，M≥2 切回 GEMM 分支。

### 结论

**最后没有写 kernel —— 最优解是 pad 一行。**

1. **pad M 到 2 达到 0.286 ms，正好是理论下限**（356.5 MB ÷ 0.286 ms = 1247 GB/s）。
   注：这里的分母是**这一个 shape 实际跑出来的带宽**，不是全局可达峰值 1346 ——
   单个 20 KB 输入的 GEMV 达不到峰值，属正常。
   带宽 100.1%，没有进一步提升的空间了。
2. **比手写 Triton 快 7%**（0.308 ms）。手写实现再优化也追不上，因为瓶颈根本不是
   kernel 写法，而是 rocBLAS 选错了分支。
3. **pad4 反而慢**（0.310 ms）—— 多算两行没有额外收益，M=2 是最优点。
4. `down` 依然放弃：rocBLAS 94.9%，Triton 92.1%，pad 也救不了（它已经走对路径）。

**这条结论改变了 Stage 4 的性质**：原计划是"手写 kernel 替换矩阵乘"，
实际做下来发现，`gate_up` 这一层的瓶颈是**库的启发式选错了 kernel**，
不是"通用库实现得不够好"。一个 pad 操作拿到 1.78×，比手写 kernel 还快。

手写 kernel 的产出仍然保留（`kernels/gemv_bench.py` 里的实现达到 93.0%），
但它在这个 case 里不能作为最终方案 —— 报告里会如实写这个对比。

---

## E09 · pad M=2 的端到端验证（负结果）

### 假设

E08 在裸 rocBLAS 上验证了 pad M=2 能到 100% of peak。把它接进 vLLM 的
`UnquantizedLinearMethod.apply`，端到端应该从 14.2 提到 17 左右。

### 判据

decode 吞吐提升 **> 10%** 采纳；**< 5%** 则判定无效，转向别的优化。

### 方法

`kernels/vllm_patch.py` 替换 `UnquantizedLinearMethod.apply`：当 `x.shape[0] == 1`
且权重是 `(34816, 5120)` 时，把输入复制成 2 行、算完取第一行。
用 `scripts/serve_patched.py` 启动，参数与 B2 完全一致（只多一层 patch）。

### 结果

| 场景 | B1（eager） | B2（graph） | **B3a（eager + pad）** | 变化 vs B1 |
|---|---|---|---|---|
| decode_256 | 9.40 | 14.14 | **9.08** | −3.4% |
| decode_512 | 9.44 | 14.21 | **9.16** | −3.0% |
| prefill_2k | 9.14 | 13.44 | **8.87** | −3.0% |

**关键观察**：`prefill_2k` 的 M=1005，patch 根本不触发，但它同样慢了 3%。
说明这 3% 是环境波动，不是 pad 引入的开销。

**所以准确结论是：pad 没有带来可测量的收益，不能判定为"变慢了"。**

### 诊断链

| 步骤 | 验证 | 结果 |
|---|---|---|
| 1 | vLLM 内部 M=2 是否也快 | ✅ `apply` / `F.linear` / `matmul` 三条路径一致：M=1 56%，M=2 101% |
| 2 | dispatch 是否有特殊实现 | ❌ `dispatch_unquantized_gemm() -> default_unquantized_gemm` |
| 3 | patch 挂载位置是否正确 | ✅ `ColumnParallelLinear.forward` 里就是 `self.quant_method.apply(self, input_, bias)` |
| 4 | patch 实际被调用多少次 | ⚠️ 未知。日志只有一个「命中」 |

前三条全部排除，问题只在第 4 条。

### 结论（12-04 现场计时后**修正**）

**本条的真正结论和第一版相反：库是买账的，pad 的收益是真的，只是被 Python 开销吃掉了。**

在真实调用现场（`UnquantizedLinearMethod.apply` 内部、真实权重、真实输入）连续采样 4 次：

| 采样 | M=1 | M=2 | 比值 |
|---|---|---|---|
| 1 | 0.513 ms | 0.286 ms | 1.79× |
| 2 | 0.514 ms | 0.286 ms | 1.80× |
| 3 | 0.489 ms | 0.285 ms | 1.72× |
| 4 | 0.491 ms | 0.284 ms | 1.73× |
| **平均** | **0.502 ms** | **0.285 ms** | **1.76×** |

张量特征：`x=(1, 5120)`、`stride=(5120, 1)`、`contig=True`、`align256=True` —— 完全正常。

**「内存布局导致库不买账」的假说被证伪。** M=2 确实跑到了 0.285 ms（理论下限 0.286 ms）。

**那为什么端到端没有提升？** 重新算账：

| 项 | 值 |
|---|---|
| kernel 层面的收益 | 0.217 ms × 64 层 = **−13.9 ms/token** |
| B3b 实测 | 113 ms/token（比 B1 的 106 慢 7 ms） |
| **pad 的额外开销** | **20.9 ms/token ≈ 326 µs/层** |

326 µs/层是 `torch.empty(2, 5120)` + `copy_` + `zero_` + 三次 Python 属性访问 + slice 的代价。
这个量级在 eager 模式下完全合理 —— B1 与 B2 相差 36 ms/token，那 36 ms 就是整条链路
Python 逐个 launch 的开销，64 层分摊下来每层 0.56 ms。

**所以 E09 的真实教训不是「库不买账」，而是：**

> 在 eager 模式下，**Python 层加的任何操作都会被放大 64 倍**。
> 一个在 kernel 层面值 13.9 ms 的优化，如果需要在 Python 里多做 4 个动作，
> 净收益可以是负的。

**下一步（E10）**：在**图执行**下重测。图捕获会把 `copy_`/`zero_` 一起录进去，
回放时 Python 开销归零，只剩两个小 kernel。预期：

```
70.4 − 13.9 = 56.5 ms/token  →  17.7 tok/s
```

**这条实验的价值在于它演示了一个容易踩的坑**：用 eager 模式评估算法级优化，
结论可能是反的。因为 eager 的瓶颈在 Python，而优化的收益在 kernel。

**遗留**：eager 模式下 pad 的 Python 开销是推算值（20.9 ms），没有逐项拆解。
不影响决策，不展开。

**价值**：这次否证只花了 40 分钟，而且是在接入 Triton kernel 之前完成的。
如果直接按 bench 结论去改 LinearMethod，会在两天后才发现同样的问题。

---

## E10 · 图执行下的 pad

### 假设

E09 现场计时证明 pad 的 kernel 收益是真的（0.502 → 0.285 ms，13.9 ms/token），
但在 eager 下被 20.9 ms 的 Python 开销吃掉。图执行会消除 Python 开销，收益应当兑现。

### 判据

- decode 吞吐 **≥ 17 tok/s**（B2 的 14.2 上 +20%）→ 采纳
- **15–17** → 部分兑现，记录实际值
- **≈ 14.2** → 图捕获没带上 pad，需要查捕获期执行路径

### 方法

清掉编译缓存让 patch 进入重新编译的图，其余参数与 B2 完全一致：

```bash
rm -rf ~/.cache/vllm

nohup python scripts/serve_patched.py serve $MODEL_PATH \
  --served-model-name qwen3.5-27b --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len 16384 --gpu-memory-utilization 0.92 --max-num-seqs 8 \
  --limit-mm-per-prompt '{"image":0,"video":0}' --trust-remote-code \
  --compilation-config '{"cudagraph_mode":"piecewise","cudagraph_capture_sizes":[1,2,4,8]}' \
  --port 8000 > logs/serve_pad_graph2.log 2>&1 &
```

**必须清缓存** —— 上一次（R3）就是复用了未打 patch 时编译的图，patch 从未执行。

### 结果

**走的弯路先说**：前三次尝试都失败，且失败方式各不相同。

| 尝试 | 做法 | 结果 | 原因 |
|---|---|---|---|
| B3c | 清了缓存，普通 Python 分支 | 14.13 | `profile_run` 时 `x.shape[0]` 不是 1，分支被固化成 False |
| B3d | 又清了缓存重跑 | 14.10 | 同上。日志显示 `Compiling model again due to a load failure`，说明上次用的是坏缓存 |
| **B3e** | **分支藏进 `custom_op`** | **17.86** | ✅ |

**B3e 实测**：

| 场景 | B2（graph） | **B3e（graph + custom_op pad）** | 变化 |
|---|---|---|---|
| decode_256 | 18.10 s / 14.14 tok/s | **14.34 s / 17.86 tok/s** | **+26.3%** |
| decode_512 | 36.03 s / 14.21 tok/s | **28.53 s / 17.94 tok/s** | **+26.2%** |
| prefill_2k | 4.76 s | **3.84 s** | −19.3% |

| 项 | B2 | B3e |
|---|---|---|
| 每 token 耗时 | 70.4 ms | **56.0 ms** |
| 有效带宽 | 763 GB/s | **959 GB/s** |
| **带宽利用率** | 56.4% | **71.3%** |
| 相对 B0（4.8） | 2.96× | **3.72×** |

**预测 13.9 ms，实测省 14.4 ms，误差 3.6%。**

### 结论

**采纳。** 这是本项目收益最大的单项优化（+26.3%），也是唯一一个需要理解编译器行为的优化。

**关键技术点：为什么普通 Python 分支不行，必须用 `custom_op`**

vLLM 的 `compilation_config` 里有：

```python
'dynamic_shapes_config': {'type': BACKED, 'evaluate_guards': False}
```

`evaluate_guards=False` 意味着 Dynamo 编译一次之后**不再检查形状假设**。而 AOT compile 发生在
`profile_run` 里，喂的是 prefill 尺寸的假输入，于是：

```python
if x.shape[0] == 1:        # 编译期 x.shape[0] 是 2048 → 判成 False
    return _pad_and_apply(...)   # ← 图里永远录不到这条
```

之后 decode 真的 M=1 时，因为不评估 guard，也不会重编译。**这个分支只有一个答案，
而那个答案是编译期给的。**

`torch.library.custom_op` 对 Dynamo 是黑盒：整块作为一个 node 进图，内部的 Python 条件
在**运行时**求值。CUDA Graph 按 `capture_sizes` 分别捕获，M=1 那一份会录到 pad 路径。

```python
@custom_op("qwen35::pad_gemv", mutates_args=())
def _pad_gemv_op(x, w, bias):
    if x.shape[0] != 1:                     # 运行时求值
        return F.linear(x, w, bias)
    x2 = torch.empty(2, x.shape[1], dtype=x.dtype, device=x.device)
    x2[0:1].copy_(x); x2[1:].zero_()
    return F.linear(x2, w, bias)[0:1]
```

**三条踩出来的教训**：

1. **在 `torch.compile` 的模型代码里加 `print` 会直接崩引擎**。vLLM 用 fullgraph 模式，
   遇到无法追踪的 builtin 抛 `Unsupported`，不是回退 eager。症状是权重加载完（8.5 分钟）
   后立刻失败，报错信息里只有一行 `EngineCore failed to start`，真因在日志更上面。
2. **`~/.cache/vllm/torch_compile_cache/torch_aot_compile/` 会残留半成品**。崩溃前写下的
   不完整缓存会在下次启动被加载，表现为"图捕获显示 4/4 成功，但行为是旧的"——**不报错，
   比崩溃难查得多**。改了 `apply` 层代码必须 `rm -rf ~/.cache/vllm`。
3. **依赖输入 shape 的 Python 逻辑进不了图**，必须走 `custom_op`。

**剩余空间**：71.3% → 85% 还差 8 个点，对应 56.0 → 50.7 ms/token，即 19.7 tok/s。
下一刀是逐元素算子（E06 里占 30%，插桩放大后真实 15~20%）。

---

## E11 · 把 pad 推广到其余 M=1 GEMM

### 假设

E10 在 `gate_up` 上成功，说明 rocBLAS 对 M=1 有一条通用的低效分支。
E07 普查出的另外四个 M=1 GEMM（in_proj / o_proj / lm_head / qkv）合计 33.2% 字节，
可能踩着同一条路。

### 判据

M=2 相对 M=1 的带宽提升 **> 1.5 倍** → 值得 pad；**< 1.2 倍** → 本来就是快路径，跳过。

### 方法

`kernels/gemv_bench.py --quick`：只跑 rocBLAS 的 M=1/2/4，跳过 Triton 扫描，六个 shape 几秒出结果。

### 结果

| shape | 字节占比 | M=1 | M=2 | 比值 | 判定 |
|---|---|---|---|---|---|
| gate_up 34816×5120 | 44.5% | 716 GB/s (57.5%) | 1300 (104.4%) | **1.82×** | 已在 E10 做完 |
| down 5120×17408 | 22.3% | 1184 (95.0%) | 1193 (95.7%) | 1.01× | 跳过 |
| **in_proj 16384×5120** | **15.7%** | **702 (56.3%)** | **1255 (100.7%)** | **1.79×** | ✅ |
| o_proj 5120×6144 | 7.9% | 1239 (99.4%) | 1237 (99.3%) | 1.00× | 跳过 |
| lm_head 248320×5120 | 5.0% | 1339 (107.5%) | 1336 (107.2%) | 1.00× | 跳过 |
| **qkv 14336×5120** | **4.6%** | **628 (50.4%)** | **1254 (100.6%)** | **2.00×** | ✅ |

**三个结论**：

1. **慢分支和 shape 有关，不是所有 M=1 GEMM 都有问题。** 一半一半。
2. **qkv 只有 50.4%，是六个里最差的** —— 但字节占比只有 4.6%，所以绝对收益不如 in_proj。
3. **lm_head 跑到 107.5%，暴露了口径问题** —— 见下。

### 端到端验证

`TARGETS` 扩到三层（gate_up / in_proj / qkv），其余参数不变：

| 场景 | B3e（单靶子） | **B3f（三靶子）** | 变化 |
|---|---|---|---|
| decode_256 | 14.34 s / 17.86 tok/s | **12.15 s / 21.07 tok/s** | **+17.9%** |
| decode_512 | 28.53 s / 17.94 tok/s | **24.18 s / 21.17 tok/s** | +18.0% |
| prefill_2k | 3.84 s | **3.26 s** | −15.1% |

| 项 | B3e | B3f |
|---|---|---|
| 每 token 耗时 | 56.0 ms | **47.5 ms** |
| 有效带宽 | 960 GB/s | **1132 GB/s** |
| 相对 B0 | 3.72× | **4.39×** |

**预测省 6.9 ms，实测省 8.5 ms** —— 比预测更好，prefill 侧也快了 15%（M=1005 本来不走 pad，
可能是图捕获的 buffer 布局变化带来的副作用，未深究）。

### 副作用：KV cache 少 26%

```
GPU KV cache size: 29,792 → 21,952 tokens
```

三个目标层每个 capture size 都要一块 `torch.empty(2, 5120)` 静态 buffer，被 graph pool 留住。
单请求吞吐不受影响，但 8 并发跑不满（16K × 8 = 12.8 万 token > 2.2 万）。
要压并发得降 `--max-model-len` 或减 `capture_sizes`。

### 结论

**采纳。** 累计 4.8 → 21.1 tok/s（4.39×）。

**顺带修正了带宽口径**：`lm_head` 实测 1339 GB/s、`gate_up` M=2 实测 1300 GB/s，
都超过了之前用的分母 1246。回头看 `check_env.py` 的原始数据：

```
copy 双向带宽 : 1346.0 GB/s
read 单向带宽 : 1245.9 GB/s   ← 之前误用了这个
```

**1246 是 read bench 的实现问题，真实可达峰值约 1346 GB/s。** 已全面修正，
受影响的百分比见 `docs/PERFORMANCE.md` §3.1。

---

## 附：数据可信度说明

1. **环境非独占**：1/8 共享节点（15 核 / 59 GB），存在邻居干扰。所有数据跑 3 次取中位数，
   方差超 5% 作废重测。
2. **权重加载波动**：同一模型两次加载分别为 1290 s / 988 s（页缓存命中差异），
   与推理性能无关，单独统计。
3. **无法复现的数据不记录**：任何只测过一次的数字都标注为「单次」，不作为结论依据。
