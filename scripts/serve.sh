#!/bin/bash
# vLLM 服务管理
# 用法:
#   bash serve.sh start [eager|graph]   启动（默认 graph）
#   bash serve.sh stop                  停止（含 EngineCore 子进程）
#   bash serve.sh logs [n]              看日志尾部
#   bash serve.sh status                进程 + 显存
#   bash serve.sh verify                确认关键参数是否真的生效
#   bash serve.sh wait                  等待 API server 就绪

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ ! -f "$SCRIPT_DIR/env.sh" ]; then
    echo "错误: 找不到 $SCRIPT_DIR/env.sh" >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

: "${MODEL_PATH:?MODEL_PATH 未设置，检查 env.sh}"
LOG_DIR="${LOG_DIR:-/root/private_data/logs}"
mkdir -p "$LOG_DIR"

MODE="${2:-graph}"
PORT=8000
LOG="$LOG_DIR/serve_${MODE}.log"
NAME=qwen3.5-27b

# ---- 单卡参数（按 54 GB 权重配）----
MAXLEN=16384
GPUMEM=0.92
MAXSEQS=8
# ------------------------------------

COMMON_ARGS=(
  --served-model-name "$NAME"
  --dtype bfloat16
  --tensor-parallel-size 1
  --max-model-len "$MAXLEN"
  --gpu-memory-utilization "$GPUMEM"
  --max-num-seqs "$MAXSEQS"
  --limit-mm-per-prompt '{"image":0,"video":0}'
  --trust-remote-code
  --port "$PORT"
)

case "$MODE" in
  eager)
    MODE_ARGS=(--enforce-eager)
    ;;
  graph)
    # 只写 capture_sizes 不会触发捕获，cudagraph_mode 必须显式指定
    MODE_ARGS=(--compilation-config
               '{"cudagraph_mode":"piecewise","cudagraph_capture_sizes":[1,2,4,8]}')
    ;;
  *)
    echo "未知模式: $MODE（可选 eager | graph）" >&2
    exit 1
    ;;
esac

kill_all() {
    ps -ef | grep -iE "vllm|enginecore" | grep -v grep \
        | awk '{print $2}' | xargs -r kill -9 2>/dev/null
    sleep 3
}

case "${1:-}" in
  start)
    kill_all
    nohup vllm serve "$MODEL_PATH" "${COMMON_ARGS[@]}" "${MODE_ARGS[@]}" \
      > "$LOG" 2>&1 &
    echo "已启动 [$MODE]  PID=$!"
    echo "日志: $LOG"
    echo "下一步: sleep 30 && bash serve.sh verify"
    ;;

  stop)
    kill_all
    echo "已停止，显存状态："
    hy-smi | sed -n '4,5p'
    ;;

  logs)
    tail -"${2:-40}" "$LOG"
    ;;

  status)
    echo "--- 进程 ---"
    ps -ef | grep -iE "vllm|enginecore" | grep -v grep || echo "无运行中的 vllm"
    echo "--- 显存 ---"
    hy-smi | sed -n '4,5p'
    ;;

  verify)
    if [ ! -f "$LOG" ]; then echo "日志不存在: $LOG" >&2; exit 1; fi
    echo "--- 关键参数 ---"
    grep -oE '"(cudagraph_mode|mode)":[^,]*' "$LOG" | head -4
    echo "--- 图捕获是否生效 ---"
    if grep -q "PIECEWISE" "$LOG"; then
        echo "OK: cudagraph_mode = PIECEWISE"
    else
        echo "警告: 没看到 PIECEWISE，图可能未启用"
    fi
    echo "--- eager 是否关闭 ---"
    if grep -q "Enforce eager set" "$LOG"; then
        echo "警告: 仍在 eager 模式"
    else
        echo "OK: 非 eager"
    fi
    ;;

  wait)
    echo "等待 API server 就绪（最多 45 分钟）..."
    for i in $(seq 1 540); do
      if grep -q "Application startup complete" "$LOG" 2>/dev/null; then
        echo "就绪（耗时 $((i*5)) 秒）"
        grep -E "Loading weights took|KV cache size|Capturing" "$LOG" | tail -3
        exit 0
      fi
      if grep -qE "EngineCore failed to start|Traceback" "$LOG" 2>/dev/null; then
        echo "启动失败，错误摘要："
        grep -iE "error|longer than|out of memory|RuntimeError" "$LOG" | head -10
        exit 1
      fi
      sleep 5
    done
    echo "超时未就绪，看日志: bash serve.sh logs 60"
    exit 1
    ;;

  *)
    echo "用法: bash serve.sh {start [eager|graph]|stop|logs [n]|status|verify|wait}"
    exit 1
    ;;
esac
