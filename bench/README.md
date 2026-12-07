# 压测数据

`bench.py` 的输出，每项 3 次取中位数。命名规则：`<编号>_<配置描述>.csv`。

| 文件 | 时间 | 配置 | decode_256 |
|---|---|---|---|
| `B2_graph.csv` | 12-03 | CUDA Graph，`gate_up` 未优化 | 14.14 tok/s |
| `B3a_pad_eager.csv` | 12-04 | eager + pad（Python 开销吃掉收益） | 9.08 |
| `B3b_pad_eager2.csv` | 12-05 | 同上，复现 | 8.84 |
| `B3e_pad_customop.csv` | 12-05 | graph + `custom_op`（`gate_up` 一层） | 17.86 |
| `B3f_three_targets.csv` | 12-07 | graph + 三层（`gate_up` / `in_proj` / `qkv`） | **21.07** |

缺 B1（9.4 tok/s）的 CSV —— 那次是手动 `curl` 测的，没有跑 `bench.py`，数字记在
`docs/runs.md` 里。

`B3a` / `B3b` 是失败记录，保留下来是因为它们证明了「eager 下 pad 无效」这个结论，
对应 `experiments.md` 的 E09。
