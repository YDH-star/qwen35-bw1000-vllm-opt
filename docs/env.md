# 环境记录

## 1. 平台与实例

| 项 | 值 |
|---|---|
| 平台 | SCNet 超算互联网（scnet.cn） / 底层 Sugon |
| 区域 | 华中一区【AR】 / 113 组 |
| 实例形态 | Notebook（JupyterLab），可 SSH |
| 加速卡 | 异构加速卡 **BW-1** × 1（64GB，`gfx936`） |
| CPU / 内存 | 15 核 / 59 GB（1/8 节点配额，**非独占**） |
| 系统盘 | 50 GB（容器 overlay，关机即丢） |
| 文件存储 | 400 GB（持久） |
| 单次运行上限 | 72 小时 |
| 计费 | 卡时 = 卡数 × 小时；关闭（非释放）不计费 |

## 2. 存储路径映射

| 容器内 | 宿主机 | 用途 |
|---|---|---|
| `/root/private_data` | `/public/home/<user>` | **个人持久**，代码/模型/环境都放这 |
| `/root/group_data` | `/public/share/<user>` | 团队共享 |
| `/root/public_data` | `/public/SothisAI/sharingCenter` | 平台共享（**只读**） |

模型路径：

```
/root/private_data/SothisAI/model/Aihub/Qwen3.5-27B/main/Qwen3.5-27B
```

## 3. 软件栈

| 组件 | 版本 | 备注 |
|---|---|---|
| DTK | 26.04 | `/opt/dtk` → `/opt/dtk-26.04` |
| Python | 3.10.12 | 镜像自带 |
| PyTorch | 2.10.0+das | hip 6.3.26093 |
| vLLM | 0.18.1 | hcu 平台插件（`vllm_hcu:hcu_platform_plugin`） |
| flash_attn | 2.8.3 | |
| Triton | 3.5.0 | |
| 镜像 | `xinferece-vllm018-dtk26.04-jupyter:vllm018-ubuntu22.04-dtk26.04-qwen3.6` | 52.47 GB |

## 4. DAS 软件源

```bash
pip config set global.index-url https://pypi.sourcefind.cn/release/dtk2604/
pip config set global.trusted-host pypi.sourcefind.cn
```

通道：

- Release：`https://pypi.sourcefind.cn/release/dtk2604/`
- Nightly：`https://pypi.sourcefind.cn/nightly/dtk2604/`

该源下 vLLM 只有 `0.11.0` 和 `0.9.2` 两个版本（**均不支持 Qwen3.5**，`registry.py` 里无 `Qwen3_5` 条目）。
所以改用社区镜像方案。

## 5. 网络

容器默认无外网，需通过平台代理（**账号密码不入库，从平台公告处获取**）：

```bash
export http_proxy="http://<user>:<pass>@<proxy-host>:<port>"
export https_proxy="$http_proxy"
export no_proxy="localhost,127.0.0.1,::1,10.0.0.0/8"
```

`no_proxy` 必须包含 `127.0.0.1`，否则本地压测 `curl 127.0.0.1:8000` 会被塞进代理绕一圈。

## 6. 硬件状态

```bash
hy-smi --showclocks     # fclk 1390 / mclk 1800 / sclk 1500(level 10) / pcie 32GT/s x16
hy-smi --setperflevel high    # ← 必做，否则 Perf=manual 会动态降频
```

| 指标 | 值 |
|---|---|
| 显存 | 65520 MiB（63.98 GiB） |
| PwrCap | 1000 W |
| 空载 | 约 52°C / 82 W |
| 架构 | `gfx936:sramecc+:xnack-`（ECC 开启） |

## 7. 踩坑记录

### 7.1 DTK 版本必须与资源组一致

资源组给 DTK 26.04，镜像若是 `dtk25.04` 或 `dtk24.04`，BW1000 驱动不起来。
**选镜像只看 DTK 那一栏是不是 26.04。**

### 7.2 vLLM 的 `torchXXX` 后缀是硬约束

```
PyTorch 2.9.0  →  torch 2.9.0+das.opt1.dtk2604  →  只能装 *.torch290 的 vllm
PyTorch 2.10.x →  torch 2.10.0+das...           →  只能装 *.torch2100
```

装错会 `undefined symbol`。选 PyTorch 版本 = 选能装到哪个 vllm。

### 7.3 pip 依赖解析会"假死"

das 源上 `pip install vllm` 的 resolver 极慢（本地版本号 `+das.opt1.dtk2604.torch290` 参与回溯）。
**先用 `pip download --no-deps` 只取 wheel**，几十秒就能看清里面有什么。

### 7.4 多模态模型 `profile_run` 造虚假视频导致崩溃

Qwen3.5-27B 是 `Qwen3_5ForConditionalGeneration`（带 vision encoder）。vLLM 启动时
`profile_run` 会构造 dummy 多模态输入，默认假视频产生 **229384 token**，超过 vision
encoder 的 **131072** 上限 → 位置编码越界 → engine core 死。

日志只显示：

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

**真正的错误在上面几十行**：

```
Token indices sequence length is longer than the specified maximum sequence length
for this model (229384 > 131072)
```

解法（纯文本用途）：

```bash
--limit-mm-per-prompt '{"image":0,"video":0}'
```

启动日志会确认：`All limits of multimodal modalities supported by the model are set to 0, running in text-only mode.`

### 7.5 `--enforce-eager` 同时关掉 compile 和图

```
Enforce eager set, disabling torch.compile and CUDAGraphs
compilation_config: mode=NONE, cudagraph_mode=NONE
```

排查阶段用它快速跑通是对的，但**测性能前必须去掉**。

### 7.6 JupyterLab 长任务会断连

加载 50GB 权重时 `Server Connection Error` 是前端 WebSocket 断了，**服务本身没事**。
长时间任务改用 SSH + `nohup` 或 `tmux`，别依赖浏览器。

### 7.7 release 和关机不是一回事

| 操作 | 后果 |
|---|---|
| 关机 / 停止 | 实例保留，配置在，**不计卡时** |
| 释放 | 实例删除，配额回公共池，**可能被别人抢走** |

BW 卡紧张时**只关机，不释放**。

### 7.8 停服务要连 EngineCore 一起杀

vLLM V1 的 engine core 跑在独立子进程，且用 `setproctitle` 把进程名改成了
`VLLM::EngineCore` —— **命令行里没有 "vllm serve" 字样**，主进程死后它被 init 收养（PPID=1），
继续占着显存。

```bash
pkill -9 -f "vllm serve"      # 只杀主进程，显存仍占 92%
ps -ef | grep -i vllm         # → root 2960 1 ... VLLM::EngineCore
kill -9 2960                  # 才真正释放
```

通用写法（大小写都覆盖）：

```bash
ps -ef | grep -iE "vllm|enginecore" | grep -v grep | awk '{print $2}' | xargs -r kill -9
```

杀完必须确认 `hy-smi` 的 `VRAM%` 回到 0%。

> 这与 7.4 的 `Failed core proc(s): {}` 同源：主进程与 engine core 是两条命，
> 主进程感知不到子进程的真实状态。

### 7.9 实测带宽只有标称的 78%

`tools/check_env.py` 实测：copy 双向 **1346 GB/s**、read 单向 1246 GB/s（标称 1600）。

**所有 % of peak 必须用 1346（copy 双向）做分母。** read 单向 1246 偏低，因为 `torch.sum`
的归约开销拖了后腿 —— 佐证是 `lm_head` 的 GEMM 实测跑到 1339 GB/s，远超 1246。
用标称 1600 会把 decode 天花板算成 29.6 tok/s，
实际只有 **23.1**，差 28% —— 所有百分比会系统性虚低，得出"还有 3 倍空间"的错误结论。

### 7.10 DCU 上 torch.profiler 抓不到 kernel，用 hipprof

`torch.profiler` 在 DTK 上只能拿到 `hipDeviceSynchronize` 一类 runtime API，
**没有 kernel 级事件** —— 导出的 chrome trace 只有 57 个事件、0.0 MB。

DTK 自带 profiler 在 `/opt/dtk/bin/`（未进 PATH）：

| 工具 | 用途 |
|---|---|
| `hipprof` | 包住命令采集（**不支持 attach 到已有 PID**） |
| `hipprof_ctrl` | 控制端 |

只出统计、不生成 trace（数据量可控）：

```bash
hipprof --hip-trace --stats -o logs/hipprof/hipprof \
  python tools/profile_offline.py --out logs/profile --rounds 10 --no-torch-prof
```

产物：

| 文件 | 内容 |
|---|---|
| `hipprof.hipkernel.csv` | **kernel 统计**（Name/Calls/TotalDurationNs/AverageNs/Percentage） |
| `hipprof.hiptrace.csv` | HIP API 统计 |
| `hipprof.db` | SQLite，可用 `--db` 二次导出 |

> **口径**：插桩采集会给每个 kernel 加 begin/end 开销，小 kernel 被高估得最厉害。
> 占比可信，绝对耗时不可信。

---

## 8. 权重加载耗时参考

| 场景 | 耗时 |
|---|---|
| 首次（11 分片，冷读） | 1290 s |
| 第二次（有页缓存） | 988 s |
| 平均 | 约 2.3 GB/min（38 MB/s） |

偏慢，后续可试 `--load-format fastsafetensors` 或调大
`VLLM_FASTSAFETENSORS_QUEUE_SIZE`。
