#!/bin/bash
# YourMed 前端重启脚本
# 使用方法: ./restart_frontend.sh
# 会先停止现有前端进程，再重新启动
# 注意：通常前端不需要重启，Vite 支持热更新

cd /Users/mac/Desktop/YourMed/frontend

echo "=========================================="
echo "  YourMed 前端重启"
echo "=========================================="

# 查找并停止现有前端进程
FRONTEND_PID=$(lsof -ti :5173)
if [ -n "$FRONTEND_PID" ]; then
    echo "停止现有前端进程 (PID: $FRONTEND_PID)..."
    kill -9 $FRONTEND_PID 2>/dev/null
    sleep 1
    echo "已停止"
else
    echo "没有发现运行中的前端进程"
fi

echo ""
echo "重新启动前端服务..."
echo "地址: http://localhost:5173"
echo "按 Ctrl+C 停止服务"
echo "=========================================="

# 启动前端开发服务器
npm run dev
