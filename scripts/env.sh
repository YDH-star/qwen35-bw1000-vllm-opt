#!/bin/bash
# 环境变量（容器内 source 后使用）
# 注意：代理密码不入库，需要时手动解开下面两行的注释并填入

export HIP_VISIBLE_DEVICES=0
export PYTORCH_ROCM_ARCH=gfx936
export VLLM_FASTSAFETENSORS_QUEUE_SIZE=8
export no_proxy="localhost,127.0.0.1,::1,10.0.0.0/8"

# 平台代理（仅下载依赖时需要；密码请自行填写，勿提交到仓库）
# export http_proxy="http://<user>:<pass>@<proxy-host>:<port>"
# export https_proxy="$http_proxy"

# 路径
export MODEL_PATH=/root/private_data/SothisAI/model/Aihub/Qwen3.5-27B/main/Qwen3.5-27B
export PROJ=/root/private_data/proj2
export LOG_DIR=/root/private_data/logs

mkdir -p "$LOG_DIR"

echo "[env] HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES  arch=$PYTORCH_ROCM_ARCH"
echo "[env] MODEL_PATH=$MODEL_PATH"
