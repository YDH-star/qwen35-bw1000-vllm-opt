# 技术报告：Qwen3.5-27B 在海光 BW1000 上的推理部署与优化

> 配套：[`PERFORMANCE.md`](PERFORMANCE.md) 为性能数据与方法，
> [`../experiments.md`](../experiments.md) 为实验台账。

---

## 1. 项目概述

### 1.1 目标

在单张国产海光 DCU（BW1000，64 GB HBM2E）上，用 vLLM 完成 Qwen3.5-27B
全量 BF16 权重的服务化部署，并在此基础上做推理性能优化。

### 1.2 为什么选这个模型

Qwen3.5-27B 不是标准 Transformer。64 层中 **48 层为 Gated DeltaNet 线性注意力**，
其余 **16 层为门控全注意力**（每 4 层一组，3:1 混合），带 MTP 头，原生 262K 上下文。

选择它的理由是它同时覆盖了国产卡上做 LLM 推理的三类难点：

| 难点 | 表现 |
|---|---|
| 访存瓶颈 | decode 计算强度仅 1 FLOP/byte，算力几乎完全闲置 |
| 混合架构 | 两套注意力、两套 cache（paged KV + recurrent state），框架需同时管理 |
| 生态适配 | das 版本链严格耦合，环境本身即是一道工程题 |

### 1.3 本文的组织方式

先建立理论边界（§3），再推导部署参数（§4），然后记录优化实践（§5），
最后总结排查经验（§6）。**每个结论都对应一组可复现的数据。**

---

## 2. 模型与硬件画像

### 2.1 硬件

| 项 | 值 | 对优化的含义 |
|---|---|---|
| 显存 | 64 GB HBM2E（实测 65520 MiB） | 27B BF16 占 50.3 GiB，单卡可装下 |
| 带宽 | 1.6 TB/s | **decode 阶段的唯一硬约束** |
| 算力 | FP16/BF16 480 TFLOPS | prefill 才有用 |
| 架构 | `gfx936`，80 CU，**wavefront 64** | 写 kernel 时 warp 是 64 线程，非 NVIDIA 的 32 |
| 功耗上限 | 1000 W | 实测空载仅 82 W，存在大量闲置预算 |

### 2.2 模型（`config.json` 实测）

| 项 | 值 |
|---|---|
| architectures | `Qwen3_5ForConditionalGeneration` |
| num_hidden_layers | 64 |
| hidden_size / intermediate_size | 5120 / 17408 |
| 全注意力 | 24 Q heads / 4 KV heads（GQA），head_dim 256 |
| 线性注意力 | 48 value heads / 16 key heads，k/v head_dim 128，conv kernel 4 |
| full_attention_interval | 4 → 48 线性 + 16 全注意力 |
| max_position_embeddings | 262144 |

### 2.3 两个直接推论

**推论一：KV cache 意外地省。**

每 token 每层的 KV 量为 `2(K,V) × 4 heads × 256 dim × 2 bytes = 4 KB`，
16 层合计 **64 KB/token**。262K 满上下文也只有 17.2 GB。

对比同规模的稠密模型（通常 32–64 个 KV head），这里的 KV 压力小一个量级 ——
因为全注意力层只有 16 层，且 KV head 只有 4 个。

**推论二：线性注意力需要第二套 cache。**

48 层 Gated DeltaNet 每层维护一个 recurrent state：
`48 value heads × 128 × 128 = 786 K 元素 ≈ 1.5 MB`（BF16），48 层合计 **75 MB/序列**；
加上 conv cache 约 3 MB。**这部分与上下文长度无关**，是"每序列固定开销"。

这意味着显存曲线是"台阶形"而非标准 Transformer 的"线性上升"，
也是它能支撑 262K 上下文的结构性原因。

---

## 3. Roofline：理论边界

### 3.1 计算

**decode 阶段**每生成一个 token，需要把全部权重读一遍：

- 读：27B × 2 bytes = **54 GB**
- 算：2 × 27B = **54 GFLOP**
- 计算强度：`54 GFLOP / 54 GB` = **1.0 FLOP/byte**

卡的能力边界：

- ridge point = `480 TFLOPS / 1.6 TB/s` = **300 FLOP/byte**

**计算强度比 ridge point 低 300 倍。**

### 3.2 结论

> decode 是彻底的访存受限。**优化只有两条路：少读字节，或把带宽用得更满。**
> 不存在「提升算力利用率」这个选项 —— 任何朝这个方向的尝试都是浪费。

由此得出单卡理论天花板。**这里必须用实测带宽，不是标称值**：

```
标称：1.6 TB/s   ÷ 54 GB = 29.6 tok/s   ← 高估 28%
实测：1346 GB/s  ÷ 54 GB = 24.9 tok/s   ← 以此为准
```

实测带宽由 `tools/check_env.py` 的 microbench 得出（copy 双向 1346 GB/s、
copy 双向 1346 GB/s，达成标称值的 84.1%；read 单向只有 1246，
被 `torch.sum` 的归约开销拖低，不采用）。

**这个修正不是细节。** 用标称值算，会把所有百分比压低 22%，得出"还有 3 倍空间"的
错误结论；实际规划空间约 1.4 倍。分母错了，后面每一档收益都会被误读。

扣除 kernel 效率损失与逐元素算子开销，**工程可达上限约 18–21 tok/s**。
这个区间是本项目所有优化的目标参照，而不是任一理论值。

### 3.3 为什么不做量化

4-bit 量化能把权重压到约 14 GB，带宽瓶颈直接缓解近 4 倍 —— 这是这个场景下
最"实用"的优化。但本项目坚持 BF16 全量权重，理由是：

1. 项目目标是**算子级优化**，量化会把访存瓶颈问题变简单，掩盖 kernel 层面的差距
2. 量化自身的精度与算子适配会引入新变量，干扰性能归因

这个取舍在报告中明确记录，避免"为什么不用量化"成为未回答的问题。

---

## 4. 部署方案与参数推导

### 4.1 并行度选择

| 并行度 | 每卡需读权重 | 理论 decode 上限 |
|---|---|---|
| TP=1 | 54 GB | **24.9 tok/s** |
| TP=2 | 27 GB | 49.9 tok/s |
| TP=4 | 13.5 GB | 99.7 tok/s |

TP 之所以能近乎线性提速，是因为**每卡只需读自己那份权重**，
而通信开销很小：每层 2 次 allreduce、每次 10 KB，64 层合计约 2 MB/token，
PCIe 4.0 x16 下约 61 µs —— 相对 8.4 ms 的计算时间仅 **0.7%**。

**本项目选择 TP=1，原因是资源约束（仅 1 张卡），不是性能最优解。**
这一点需要明确，避免把限制包装成设计。

### 4.2 显存预算

| 项 | 计算 | 值 |
|---|---|---|
| 卡总显存 | 65520 MiB | 63.98 GiB |
| 可用（`gpu-memory-utilization=0.92`） | 63.98 × 0.92 | 58.86 GiB |
| 权重 BF16 | 27B × 2B | 50.3 GiB |
| 剩余给 KV + 激活 | 58.86 − 50.3 | 约 8.5 GiB |
| KV 理论容量 | 8.5 GiB ÷ 64 KB | 约 14 万 token |

**实测 KV cache 只有 29,792 token**（约 1.8 GiB），比理论值少约 6.7 GiB。

推测是视觉编码器权重常驻显存所致 —— 该模型是 `ForConditionalGeneration`，
虽然已通过 `--limit-mm-per-prompt '{"image":0,"video":0}'` 禁用多模态计算，
但视觉塔的权重仍在显存中。此项列入待查（`PERFORMANCE.md` §5）。

**对单请求 decode 性能无影响**，只影响最大并发与上下文长度。

### 4.3 启动参数与依据

| 参数 | 值 | 依据 |
|---|---|---|
| `--tensor-parallel-size` | 1 | 单卡 |
| `--dtype` | bfloat16 | 全量权重，不量化 |
| `--max-model-len` | 16384 | KV 实测 2.19 万 token（三层 pad 后），先保守 |
| `--gpu-memory-utilization` | 0.92 | 权重 50.3 GiB，留 8.5 GiB 给 KV 与激活 |
| `--max-num-seqs` | 8 | 8 × 16K = 12.8 万 token，接近 KV 上限 |
| `--limit-mm-per-prompt` | `{"image":0,"video":0}` | 纯文本用途，见 §6.1 |
| `--enforce-eager` | 排查期开启 | 跑通后关闭，见 §5.2 |

---

## 5. 性能优化实践

### 5.1 第一档：硬件频率策略（1.96×）

**发现过程**：首次测量得到 4.8 tok/s，只有实测带宽上限的 19.2%。检查 `hy-smi` 发现
`Perf=manual`、`AvgPwr=82 W`，而 `PwrCap=1000 W` —— 卡只用了 8% 的功耗预算。

**处理**：`hy-smi --setperflevel high`，服务无需重启。

**结果**：

| 项 | 改前 | 改后 |
|---|---|---|
| 每 token 耗时 | 208 ms | **106 ms** |
| tok/s | 4.8 | **9.4** |
| 有效带宽 | 260 GB/s | **509 GB/s** |
| 带宽利用率 | 19.2% | **37.5%** |

**关键细节**：`sclk` 改前改后都是 1500 MHz（最高 level 10），`mclk` 都是 1800 MHz。
**变的不是频率档位，而是「是否允许动态降频」。**

`manual` 策略下频率随负载波动，而 decode 是持续均匀的访存负载，没有计算间隙让频率
回升，因此全程跑在降频状态。这一档的价值不在 1.96× 本身，而在它确立了优化顺序：
**先确认硬件实际工作状态，再谈算法。**

### 5.2 第二档：图执行（已采纳）

排查阶段开启的 `--enforce-eager` 会同时禁用 `torch.compile` 和 CUDA Graph：

```
Enforce eager set, disabling torch.compile and CUDAGraphs
compilation_config: mode=NONE, cudagraph_mode=NONE
```

27B 模型每 token 需发起数千次 kernel launch，全部由 Python 逐个发出。

去掉 `--enforce-eager` 并显式指定 `cudagraph_mode: piecewise` 后：

| 项 | eager | 图执行 |
|---|---|---|
| 每 token 耗时 | 106 ms | **70.4 ms** |
| tok/s | 9.4 | **14.2** |
| 带宽利用率 | 37.5% | **56.4%** |

省下的 36 ms 基本就是 Python 侧逐个 launch 的开销。**注意 `cudagraph_mode` 必须显式写**，
只给 `cudagraph_capture_sizes` 时该字段默认为 `NONE`，捕获不会发生 —— 这一项曾导致
一次测量失效（见 `experiments.md` E02）。

---

## 6. 关键问题与排查经验

### 6.1 多模态 profile_run 造虚假视频导致启动崩溃

**现象**：服务启动失败，报

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

**诊断过程**：报错本身零信息量。关键线索是 `Failed core proc(s): {}` 中的**空集合** ——
vLLM V1 的 engine core 运行在独立子进程，空集合意味着子进程被系统杀掉、
主进程拿不到退出码，因此没有 traceback。据此判断根因在更早的日志中。

**根因**：`profile_run` 阶段构造 dummy 多模态输入以测量显存峰值，默认假视频产生
**229384 token**，超过视觉编码器位置编码的 **131072** 上限：

```
Token indices sequence length is longer than the specified maximum
sequence length for this model (229384 > 131072)
```

随后 `fast_pos_embed_interpolate` 中的 `self.pos_embed(indices)` 索引越界。

**修复**：`--limit-mm-per-prompt '{"image":0,"video":0}'`。
启动日志确认 `running in text-only mode`。

**经验**：vLLM V1 架构下，`Failed core proc(s): {}` 为空 = 子进程被系统杀死，
不是代码逻辑错误。主进程的报错永远只有一句话，**根因必然在更上方几十行**。

### 6.2 das 版本链的强耦合

```
PyTorch 2.9.0  →  torch 2.9.0+das.opt1.dtk2604  →  只能装 *.torch290 的 vllm
PyTorch 2.10.x →  torch 2.10.0+das...           →  只能装 *.torch2100
```

wheel 文件名中的 `torchXXX` 后缀是**硬约束**，装错报 `undefined symbol`。
因此「选 PyTorch 版本」实质是「选能装到哪个 vLLM 版本」。

### 6.3 如何低成本判断某个 vLLM 版本是否支持目标模型

在 das 源上执行 `pip install` 时，本地版本标识（`+das.opt1.dtk2604.torch290`）
参与依赖回溯，解析器极慢，容易被误判为卡死。

**更快的做法**：只下载 wheel 不装，直接读内容。

```bash
pip download "vllm==<版本>" --no-deps -d /tmp/vwhl
python - <<'EOF'
import zipfile, glob
z = zipfile.ZipFile(sorted(glob.glob('/tmp/vwhl/vllm-*.whl'))[0])
print("完整性:", "OK" if z.testzip() is None else "损坏")
src = z.read('vllm/model_executor/models/registry.py').decode('utf-8', 'ignore')
for line in src.splitlines():
    if 'qwen' in line.lower():
        print(line.strip())
EOF
```

答案在 30 秒内得到：**看 `registry.py` 里有没有目标架构的注册项**，
这是比"看文件名"更权威的判断方式（实现文件可能命名不同，但注册表必须匹配
`config.json` 的 `architectures` 字段）。

### 6.4 权重加载耗时

| 场景 | 耗时 |
|---|---|
| 首次（11 分片，冷读） | 1290 s |
| 第二次（页缓存命中） | 988 s |

约 38 MB/s，对并行文件系统而言偏慢。可优化方向：`--load-format fastsafetensors`、
调大 `VLLM_FASTSAFETENSORS_QUEUE_SIZE`。

**这个数字独立于推理性能**，记录在案是为了避免"启动慢"被误认为"推理慢"。

### 6.5 DCU 上的 kernel 级 profiling

`torch.profiler` 在 DTK 26.04 上只能拿到 runtime API —— 导出的 Chrome trace 仅 57 个事件，
唯一的 GPU 事件是 `hipDeviceSynchronize`，**没有 kernel 级数据**。Kineto 的 HIP 后端
在这个版本上不完整。

可用的工具是 DTK 自带的 `hipprof`（在 `/opt/dtk/bin/`，没有进 PATH）：

```bash
hipprof --hip-trace --stats -o logs/hipprof/hipprof \
  python tools/profile_offline.py --out logs/profile --rounds 10 --no-torch-prof
```

两点限制：`--stats` 只输出聚合统计、不生成 trace（数据量可控）；**不支持 attach 到已有
进程**，只能包住命令启动，所以必须离线跑一次模型加载。

**口径**：插桩采集会给每个 kernel 加 begin/end 记录开销，小 kernel 被高估得最厉害
（本项目里 `vectorized_elementwise` 平均 254 µs，明显偏离实际）。
**占比可信，绝对耗时不可信。**

---

## 7. 结论

### 7.1 已完成

1. 在国产 BW1000 上完成 27B 全量模型的 vLLM 服务化部署，输出语义正确
2. 建立 roofline 模型，把优化目标从"感觉"变成"带宽利用率百分比"
3. 定位并修复硬件降频问题，获得 1.96× 吞吐提升（19.2% → 37.5% 带宽利用率）
4. 开启图执行，再获 1.51×（37.5% → 56.4%），累计 2.96×
5. 用 `hipprof` 抓出 decode 算子分布：GEMM 65% / 逐元素 30% / 线性注意力 3%，
   否掉了"48 层线性注意力是大头"的假设，把优化靶子收敛到 `32×16×4` 这一个 tile（14.7%）
6. 沉淀 5 类可复用的问题排查方法（§6）

### 7.2 尚未完成

1. 算子级后端对比：GEMM 后端、16 层全注意力的 attention 后端（计划）
2. 手写 GEMV：Triton 版做到 93.0% of peak，但 pad 方案更快（100.1%），最终未采用（见 E05）
3. 逐元素算子融合：占 30%（插桩放大后真实约 15–20%），需先拆清 `vectorized_elementwise`（计划）
4. 投机解码：`Qwen3_5MTP` 已在 registry 中确认可用（计划）
5. KV cache 容量：三层 pad 后 2.19 万 token（比优化前少 26%），
   原因是三个目标层的静态 buffer 被 graph pool 留住，待量化

### 7.3 方法论小结

有三条经验对后面的工作影响比较大：

1. 没有 roofline，就分不清 4.8 tok/s 是卡不行还是配置错，也没法判断剩下还有多少空间
2. 频率策略这一档就拿到 1.96×，比后面计划的算子优化加起来还多
3. 判断某个版本"不支持"某个模型时，查 `registry.py` 比看文件名可靠；
   查 `ZipFile.testzip()` 比相信"应该下完了"可靠

---

## 附录：复现清单

```bash
# 1. 环境自检（含带宽 microbench）
python tools/check_env.py

# 2. 拉高频（否则带宽只有一半）
hy-smi --setperflevel high

# 3. 起服务
bash scripts/serve.sh start graph
bash scripts/serve.sh wait

# 4. 压测
python bench/bench.py bench/result.csv
```

完整环境版本与路径映射见 [`env.md`](env.md)。
