#!/bin/bash
# YourMed 前端启动脚本
# 使用方法: ./start_frontend.sh 或双击运行

cd /Users/mac/Desktop/YourMed/frontend

echo "=========================================="
echo "  YourMed 前端服务启动中..."
echo "  地址: http://localhost:5173"
echo "  按 Ctrl+C 停止服务"
echo "=========================================="

# 启动前端开发服务器
npm run dev
