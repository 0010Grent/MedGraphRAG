#!/bin/bash
# YourMed 后端启动脚本
# 使用方法: ./start_backend.sh 或双击运行

cd /Users/mac/Desktop/YourMed

# 初始化 conda
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || \
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || \
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null

# 激活环境
conda activate healthcare-agent

# 设置环境变量（解决 OpenMP 冲突）
export KMP_DUPLICATE_LIB_OK=TRUE

echo "=========================================="
echo "  YourMed 后端服务启动中..."
echo "  地址: http://127.0.0.1:8000"
echo "  健康检查: http://127.0.0.1:8000/health"
echo "  按 Ctrl+C 停止服务"
echo "=========================================="

# 启动后端服务
uvicorn app.api_server:app --host 127.0.0.1 --port 8000
