#!/usr/bin/env bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH
export ASCEND_CUSTOM_OPP_PATH="/usr/local/python3.12.15/lib/python3.12/site-packages/deep_ep/vendors/hwcomputing${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HCCL_BUFFSIZE=2048 DEEPEP_HCCL_BUFFSIZE=2048 DEEPEP_HYBRID_DEPLOYMENT=1
export HCCL_NPU_SOCKET_PORT_RANGE="24000-24063"
export DEEPEP_NORMAL_LONG_SEQ_ROUND=1 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo HCCL_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=180
for task in "$@"
do
    echo "Starting $task at $(date -u)"
    torchrun --nnodes=1 --nproc_per_node=8 --master_addr=127.0.0.1 --master_port=29591 bench/review.py "$task"
    echo "Done $task at $(date -u)"
done
