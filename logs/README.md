# 日志目录

运行期产物，不入库（`.gitignore` 已排除 `logs/*`，仅保留本文件）。

| 文件 | 来源 |
|---|---|
| `serve_eager.log` | `bash scripts/serve.sh start eager` |
| `serve_graph.log` | `bash scripts/serve.sh start graph` |
| `profile_*.log` | `python tools/profile_offline.py` |
| `hipprof.log` | `hipprof ... > logs/hipprof.log` |
| `hipprof.hipkernel.csv` | hipprof 输出的 kernel 统计，可入库做对比 |

清理：`rm -f logs/*.log`（`.db` 和 `.csv` 建议保留，体积小且是分析依据）
