#!/bin/bash
# YourMed 后端开发模式启动脚本（自动重载）
# 使用方法: ./dev_backend.sh
# 修改 Python 代码后会自动重启服务

cd /Users/mac/Desktop/YourMed

# 初始化 conda
source ~/anaconda3/etc/profile.d/conda.sh 2>/dev/null || \
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null || \
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null

# 激活环境
conda activate healthcare-agent

# 设置环境变量
export KMP_DUPLICATE_LIB_OK=TRUE

echo "=========================================="
echo "  YourMed 后端服务 [开发模式]"
echo "  地址: http://127.0.0.1:8000"
echo "  自动重载: 已启用"
echo "  修改 Python 文件后会自动重启"
echo "  按 Ctrl+C 停止服务"
echo "=========================================="

# 启动后端服务（带自动重载）
uvicorn app.api_server:app --host 127.0.0.1 --port 8000 --reload
