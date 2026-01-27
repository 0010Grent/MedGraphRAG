#!/bin/bash
# YourMed 后端重启脚本
# 使用方法: ./restart_backend.sh
# 会先停止现有后端进程，再重新启动

cd /Users/mac/Desktop/YourMed

echo "=========================================="
echo "  YourMed 后端重启"
echo "=========================================="

# 查找并停止现有后端进程
BACKEND_PID=$(lsof -ti :8000)
if [ -n "$BACKEND_PID" ]; then
    echo "停止现有后端进程 (PID: $BACKEND_PID)..."
    kill -9 $BACKEND_PID 2>/dev/null
    sleep 1
    echo "已停止"
else
    echo "没有发现运行中的后端进程"
fi

# 初始化 conda
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || \
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || \
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null

# 激活环境
conda activate healthcare-agent

# 设置环境变量
export KMP_DUPLICATE_LIB_OK=TRUE

echo ""
echo "重新启动后端服务..."
echo "地址: http://127.0.0.1:8000"
echo "按 Ctrl+C 停止服务"
echo "=========================================="

# 启动后端服务
uvicorn app.api_server:app --host 127.0.0.1 --port 8000
