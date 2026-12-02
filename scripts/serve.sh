#!/bin/bash
# vLLM 服务管理
# 用法:
#   bash serve.sh start [eager|graph]   启动（默认 graph）
#   bash serve.sh stop                  停止
#   bash serve.sh logs [n]              看日志尾部
#   bash serve.sh status                看进程与显存
#   bash serve.sh wait                  等待 API server 就绪

set -u
source "$(dirname "$0")/env.sh" >/dev/null 2>&1

MODE="${2:-graph}"
PORT=8000
LOG="$LOG_DIR/serve_${MODE}.log"
NAME=qwen3.5-27b

# ---- 可按需调整的单卡参数 ----
MAXLEN=16384
GPUMEM=0.92
MAXSEQS=8
# ------------------------------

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
    MODE_ARGS=(--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}')
    ;;
  *)
    echo "未知模式: $MODE（可选 eager | graph）" >&2
    exit 1
    ;;
esac

case "${1:-}" in
  start)
    pkill -9 -f "vllm serve" 2>/dev/null
    sleep 3
    nohup vllm serve "$MODEL_PATH" "${COMMON_ARGS[@]}" "${MODE_ARGS[@]}" \
      > "$LOG" 2>&1 &
    echo "已启动 [$MODE]  PID=$!  日志=$LOG"
    echo "等待就绪: bash serve.sh wait"
    ;;

  stop)
    pkill -9 -f "vllm serve" 2>/dev/null
    sleep 3
    echo "已停止"
    hy-smi | sed -n '4,5p'
    ;;

  logs)
    tail -"${2:-40}" "$LOG"
    ;;

  status)
    echo "--- 进程 ---"
    ps -ef | grep "vllm serve" | grep -v grep || echo "无运行中的 vllm"
    echo "--- 显存 ---"
    hy-smi | sed -n '4,5p'
    ;;

  wait)
    echo "等待 API server 就绪（最多 40 分钟）..."
    for i in $(seq 1 480); do
      if grep -q "Application startup complete" "$LOG" 2>/dev/null; then
        echo "就绪（耗时 $((i*5)) 秒）"
        grep -E "Loading weights took|KV cache size" "$LOG" | tail -2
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
    echo "用法: bash serve.sh {start [eager|graph]|stop|logs [n]|status|wait}"
    exit 1
    ;;
esac
