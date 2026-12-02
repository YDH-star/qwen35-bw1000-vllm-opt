#!/bin/bash
# 本地 → 容器 同步辅助
#
# 方式 A（推荐，走 SSH，增量快）:
#   SCNetHost=<主机> SCNetPort=<端口> bash scripts/sync.sh push
#
# 方式 B（走 JupyterLab 上传）:
#   bash scripts/sync.sh pack
#   然后在 JupyterLab 左侧文件区上传 proj2.tar.gz，容器内:
#   mkdir -p /root/private_data/proj2 && tar -xzf proj2.tar.gz -C /root/private_data/proj2
#
# 拉取容器上的实验产物:
#   SCNetHost=... SCNetPort=... bash scripts/sync.sh pull

set -u
cd "$(dirname "$0")/.." || exit 1

HOST="${SCNetHost:-}"
PORT="${SCNetPort:-22}"
USER_NAME="${SCNetUser:-root}"
REMOTE_DIR="${SCNetDir:-/root/private_data/proj2}"
TARBALL="../proj2.tar.gz"          # 打在上级（私有）目录，避免混进仓库

EXCLUDES=(
  --exclude='.git'
  --exclude='*.log'
  --exclude='__pycache__'
  --exclude='*.pyc'
  --exclude='*.safetensors'
  --exclude='.vscode'
  --exclude='proj2.tar.gz'
)

case "${1:-}" in
  pack)
    tar "${EXCLUDES[@]}" -czf "$TARBALL" .
    echo "已打包: $(cd .. && pwd)/proj2.tar.gz  ($(du -h "$TARBALL" | cut -f1))"
    echo "（输出在仓库的上级目录，不会混进 git）"
    echo "上传到容器的 /root/private_data 后执行:"
    echo "  mkdir -p /root/private_data/proj2 && tar -xzf /root/private_data/proj2.tar.gz -C /root/private_data/proj2"
    ;;

  push)
    [ -z "$HOST" ] && { echo "请先设置 SCNetHost / SCNetPort" >&2; exit 1; }
    tar "${EXCLUDES[@]}" -czf "$TARBALL" .
    echo "推送 → $USER_NAME@$HOST:$REMOTE_DIR"
    ssh -p "$PORT" "$USER_NAME@$HOST" "mkdir -p $REMOTE_DIR"
    scp -P "$PORT" "$TARBALL" "$USER_NAME@$HOST:/tmp/$TARBALL"
    ssh -p "$PORT" "$USER_NAME@$HOST" "tar -xzf /tmp/$TARBALL -C $REMOTE_DIR && rm -f /tmp/$TARBALL"
    echo "完成。容器内: cd $REMOTE_DIR && source scripts/env.sh"
    ;;

  pull)
    [ -z "$HOST" ] && { echo "请先设置 SCNetHost / SCNetPort" >&2; exit 1; }
    mkdir -p bench/results
    scp -P "$PORT" "$USER_NAME@$HOST:$REMOTE_DIR/bench/*.csv" bench/results/ 2>/dev/null
    scp -P "$PORT" "$USER_NAME@$HOST:$REMOTE_DIR/bench/baseline.md" bench/ 2>/dev/null
    echo "已拉取实验产物到 bench/"
    ;;

  *)
    echo "用法: bash scripts/sync.sh {pack|push|pull}"
    ;;

esac
