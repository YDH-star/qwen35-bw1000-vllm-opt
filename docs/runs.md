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

## 压测结果

| # | 对应启动 | decode_256 | decode_512 | prefill_2k | 说明 |
|---|---|---|---|---|---|
| B0 | R1 | 4.8 tok/s | — | — | `Perf=manual`，卡在降频档 |
| B1 | R1 + `setperflevel high` | 9.4 | 9.44 | 9.14 | 无重启，只改硬件状态 |
| B2 | R2 | 14.14 | 14.21 | 13.44 | 图执行，带宽利用率 61.6% |
| B3a | R4 | 9.08 | 9.16 | 8.87 | eager + pad，**无提升**（对照 B1 的 9.4） |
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

### 诊断结论（12-04 重跑）

加了 shape 诊断后，日志显示：

```
[pad] 新 shape (34816, 5120)  x=(2048, 5120) dim=2
[pad] gate_up call#1-5: x=(2048, 5120) dim=2 dtype=torch.bfloat16
[pad] gate_up 命中但形状不符: x=(2048, 5120)
[pad] 累计命中 500
```

三点确认：

1. **所有层 shape 与 E07 普查完全一致**，那份表是准的
2. **patch 一直在工作**：前 5 次是 prefill（M=2048，正确跳过），之后 decode 命中 500+ 次
3. 昨天“只打印一次命中”是日志设计问题，不是 patch 失效

所以问题不是“没接上”，而是“接上了也没有收益”。重新算账：

| 项 | 值 |
|---|---|
| B1 | 106 ms/token |
| B3a / B3b | 110 ms/token |
| 差值 | +4 ms |
| pad 开销（copy + zero + 分配） | 62 µs × 64 = **4 ms** |

**多出来的正好是 pad 的固定开销**，说明 pad 之后的 linear 依然是 0.510 ms，没有变成
0.283 ms。bench 里能骗过 rocBLAS 的启发式，真实推理链路里骗不过 —— 张量的内存布局
（对齐、stride、来源 kernel）和孤立张量不一样。

### 一个额外的注意点

`vllm_hcu` 的 `ModelWeightParameter` 在构造时会调 `get_tensor_model_parallel_rank()`，
即使 `disable_tp=True` 也绕不过去。所以在离线脚本里手工构造 vLLM 的 linear 层不可行，
要么初始化分布式环境，要么改成直接看源码。

## 指标口径

| 指标 | 取自哪一行 | 注意 |
|---|---|---|
| 权重加载 | `Loading weights took` | 冷读 1290 s / 热读 13 s，差 100 倍，不能跨次比较 |
| 图捕获 | `Capturing CUDA graphs` 进度条 | 首次编译 5–10 min，缓存命中 < 1 s |
| KV cache | `GPU KV cache size` | 随 `max-model-len` 和 `gpu-memory-utilization` 变 |
| tok/s | `bench/bench.py` 的 `tok_per_s` | 含 prefill，3 次取中位数 |
