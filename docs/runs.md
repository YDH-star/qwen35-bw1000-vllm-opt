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
| B3a | R4 | 待填 | | | eager + pad，对照 B1 |

## 关键日志证据

### pad 生效（R4）

```
(EngineCore pid=21795) [pad] 命中 gate_up (34816, 5120)：M=1 -> M=2，后续每次 decode 都走这条路
```

### pad 未生效（R3）

只打印了两行 `[pad] 已挂载`（APIServer 和 EngineCore 各一次），没有「命中」。

原因：`VLLM_COMPILE` 模式下 `torch.compile` 的缓存命中了上次未打 patch 时编译的图，
`quant_method.apply` 在编译期只执行一次，回放时不再经过 Python 层。

## 指标口径

| 指标 | 取自哪一行 | 注意 |
|---|---|---|
| 权重加载 | `Loading weights took` | 冷读 1290 s / 热读 13 s，差 100 倍，不能跨次比较 |
| 图捕获 | `Capturing CUDA graphs` 进度条 | 首次编译 5–10 min，缓存命中 < 1 s |
| KV cache | `GPU KV cache size` | 随 `max-model-len` 和 `gpu-memory-utilization` 变 |
| tok/s | `bench/bench.py` 的 `tok_per_s` | 含 prefill，3 次取中位数 |
