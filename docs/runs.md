# 运行记录

每次服务启动和压测的关键指标，从日志提取。**原始日志不入库**（见 `logs/README.md`）。

目的是让"这次跑的是什么配置、得到什么数"一眼可查，不用翻几十 MB 的日志。

## 服务启动

| # | 时间 | 模式 | 权重加载 | 图捕获 | KV cache | pad 命中 | 备注 |
|---|---|---|---|---|---|---|---|
| R1 | 12-02 19:53 | eager | 1290 s | — | 29,792 | — | 冷读，11 个分片 |
| R2 | 12-03 16:48 | graph | 988 s | 约 8 min | 29,792 | — | 页缓存部分命中 |
| R3 | 12-03 20:01 | graph + patch | 13.2 s | < 1 s | 29,792 | **否** | 编译缓存命中，跑的是旧图 |
| R4 | 12-03 20:20 | eager + patch | 189 s | — | 29,792 | **是** | patch 首次真正执行 |
| R5 | 12-04 22:09 | eager + pad + 计时探针 | 1312 s | — | 29,792 | **是** | 现场取 M=1/M=2 真实耗时 |
| R6 | 12-05 21:14 | graph + pad（旧 patch） | 512 s | 4/4 | 29,792 | **否** | 崩在 Dynamo `print` Unsupported |
| R7 | 12-05 21:43 | graph + pad（去掉 print） | 72 s | 4/4 | 29,792 | 未知 | 加载了崩溃前的半成品缓存 |
| R8 | 12-05 22:14 | graph + pad（重编） | 72 s | 4/4 | 29,792 | 未知 | 缓存加载失败→重编，仍 14.1 |
| R9 | 12-05 22:50 | graph + custom_op | 约 75 s | 4/4 | 29,792 | **是** | **17.86 tok/s** |
| R10 | 12-07 15:50 | graph + 3 靶子 | 735 s | 4/4 | **21,952** | **是** | **21.07 tok/s**，KV 少 26% |

## 压测结果

| # | 对应启动 | decode_256 | decode_512 | prefill_2k | 说明 |
|---|---|---|---|---|---|
| B0 | R1 | 4.8 tok/s | — | — | `Perf=manual`，卡在降频档 |
| B1 | R1 + `setperflevel high` | 9.4 | 9.44 | 9.14 | 无重启，只改硬件状态 |
| B2 | R2 | 14.14 | 14.21 | 13.44 | 图执行，带宽利用率 56.4% |
| B3a | R4 | 9.08 | 9.16 | 8.87 | eager + pad，**无提升**（对照 B1 的 9.4） |
| B3b | R5 | 8.84 | 9.05 | 8.92 | 复现 B3a，确认 eager 下 pad 无收益 |
| B3c | R7 | 14.13 | 14.19 | 13.43 | graph + pad，**等于没做**（坏缓存） |
| B3d | R8 | 14.10 | 14.17 | 13.52 | 重编后仍 14.1，Python 分支被固化 |
| **B3e** | R9 | **17.86** | **17.94** | **16.67** | **custom_op 生效，+26.3%** |
| **B3f** | R10 | **21.07** | **21.17** | **19.63** | **推广到 in_proj + qkv，+17.9%** |
| B3b | R5（eager+诊断） | 8.84 | 9.05 | 8.92 | 复现 B3a，确认 pad 无收益 |

## 关键日志证据

### pad 生效（R4）

```
(EngineCore pid=21795) [pad] 命中 gate_up (34816, 5120)：M=1 -> M=2，后续每次 decode 都走这条路
```

### pad 未生效（R3）

只打印了两行 `[pad] 已挂载`（APIServer 和 EngineCore 各一次），没有「命中」。

原因：`VLLM_COMPILE` 模式下 `torch.compile` 的缓存命中了上次未打 patch 时编译的图，
`quant_method.apply` 在编译期只执行一次，回放时不再经过 Python 层。

## 诊断记录

### pad 为什么没生效（12-03 晚）

B3a 没有提升，逐层排查：

| 步骤 | 问题 | 结果 |
|---|---|---|
| 1 | vLLM 内部 M=2 是否也快？ | ✅ 是。`apply` / `F.linear` / `matmul` 三条路径完全一致，M=1 都是 56%，M=2 都是 101% |
| 2 | dispatch 是否走了特殊实现？ | ❌ 没有。`dispatch_unquantized_gemm() -> default_unquantized_gemm` |
| 3 | patch 挂的位置对不对？ | ✅ 对。`ColumnParallelLinear.forward` 里就是 `self.quant_method.apply(self, input_, bias)` |
| 4 | patch 有没有被调用？ | ⚠️ **只打印过一次「命中」**，实际次数未知 |

前三条都排除了，问题收敛到第 4 条：**真实调用中 `input_` 的形状和命中次数**。

明天要做的：在 patch 里打印前 5 次调用的 `x.shape` 和 `layer.weight.shape`，重启后发一个请求，
看 `input_` 到底是 `(1, 5120)` 还是 `(1, 1, 5120)` 之类的形状。

### 现场计时：M=1 与 M=2 的真实耗时（12-04，R5）

在 `UnquantizedLinearMethod.apply` 内部、用真实权重和真实输入，每 2000 次命中采样一次：

```
[pad-timing] M=1 0.513 ms | M=2 0.286 ms | x=(1, 5120) stride=(5120, 1) align256=True contig=True
[pad-timing] M=1 0.514 ms | M=2 0.286 ms | x=(1, 5120) stride=(5120, 1) align256=True contig=True
[pad-timing] M=1 0.489 ms | M=2 0.285 ms | x=(1, 5120) stride=(5120, 1) align256=True contig=True
[pad-timing] M=1 0.491 ms | M=2 0.284 ms | x=(1, 5120) stride=(5120, 1) align256=True contig=True
```

| 项 | M=1 | M=2 | 比值 |
|---|---|---|---|
| 平均耗时 | **0.502 ms** | **0.285 ms** | **1.76×** |
| % of peak（÷1346） | 51.6% | 91.0% | — |

**结论：库在真实链路里完全买账。** 张量连续、256 字节对齐、stride 正常，
M=2 直接跑到理论下限（0.286 ms）。之前"内存布局导致库不买账"的推断是错的。

**那为什么 B3b 没有提升？** 把账算全：

| 项 | 值 |
|---|---|
| kernel 收益 | 0.217 ms × 64 = **−13.9 ms/token** |
| B3b 实测 | 113 ms/token（B1 是 106） |
| **pad 在 Python 层的开销** | **20.9 ms/token ≈ 326 µs/层** |

326 µs/层 = `torch.empty(2, 5120)` + `copy_` + `zero_` + 属性访问 + slice 的总和。
参照物：B1 与 B2 相差 36 ms/token，那是整条链路 Python 逐个 launch 的代价，
64 层摊下来每层 0.56 ms —— pad 这 0.326 ms 完全在合理范围。

**教训**：eager 模式下 Python 是瓶颈，kernel 层面的收益会被 Python 开销吃掉。
评估算法级优化必须在图执行下做（E10）。

### 一个额外的注意点

`vllm_hcu` 的 `ModelWeightParameter` 在构造时会调 `get_tensor_model_parallel_rank()`，
即使 `disable_tp=True` 也绕不过去。所以在离线脚本里手工构造 vLLM 的 linear 层不可行，
要么初始化分布式环境，要么改成直接看源码。

### 为什么普通 Python 分支在图中不生效（12-05）

vLLM 的 `compilation_config` 里：

```python
'dynamic_shapes_config': {'type': BACKED, 'evaluate_guards': False}
```

`evaluate_guards=False` = Dynamo 编译一次后不再检查形状假设。AOT compile 发生在
`profile_run` 里，喂的是 prefill 尺寸的假输入，所以：

```python
if x.shape[0] == 1:   # 编译期 2048 → False，永久固化
```

之后 decode 真的 M=1 也不重编译。三次尝试的对比：

| 尝试 | 写法 | 结果 |
|---|---|---|
| B3c/B3d | 普通 Python 分支 | 14.1（分支被固化） |
| B3e | `torch.library.custom_op` | **17.86**（运行时求值） |

**同时踩到的两个坑**：

1. 编译路径里的 `print` 会让 Dynamo 抛 `Unsupported`，引擎直接起不来（R6）
2. `torch_aot_compile/` 里的半成品缓存会被下次启动加载，表现为"图捕获成功但行为是旧的"（R7）

**操作规范**：改了 `apply` 层代码，必须 `rm -rf ~/.cache/vllm`。

## 指标口径

| 指标 | 取自哪一行 | 注意 |
|---|---|---|
| 权重加载 | `Loading weights took` | 冷读 1290 s / 热读 13 s，差 100 倍，不能跨次比较 |
| 图捕获 | `Capturing CUDA graphs` 进度条 | 首次编译 5–10 min，缓存命中 < 1 s |
| KV cache | `GPU KV cache size` | 随 `max-model-len` 和 `gpu-memory-utilization` 变 |
| tok/s | `bench/bench.py` 的 `tok_per_s` | 含 prefill，3 次取中位数 |
