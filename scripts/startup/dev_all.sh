#!/bin/bash
# YourMed 开发模式一键启动脚本
# 使用方法: ./dev_all.sh
# 同时启动前后端，均支持自动重载

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo "  YourMed 开发模式启动"
echo "=========================================="

# 检查并停止已有服务
BACKEND_PID=$(lsof -ti :8000)
FRONTEND_PID=$(lsof -ti :5173)

if [ -n "$BACKEND_PID" ]; then
    echo "停止已有后端服务..."
    kill -9 $BACKEND_PID 2>/dev/null
fi

if [ -n "$FRONTEND_PID" ]; then
    echo "停止已有前端服务..."
    kill -9 $FRONTEND_PID 2>/dev/null
fi

sleep 1

# 在新终端窗口启动后端（开发模式）
osascript -e "tell application \"Terminal\" to do script \"cd '$SCRIPT_DIR' && ./dev_backend.sh\""

# 等待后端启动
sleep 3

# 在新终端窗口启动前端
osascript -e "tell application \"Terminal\" to do script \"cd '$SCRIPT_DIR' && ./start_frontend.sh\""

echo ""
echo "开发模式启动完成！"
echo ""
echo "  后端: http://127.0.0.1:8000 (自动重载)"
echo "  前端: http://localhost:5173 (热更新)"
echo ""
echo "修改代码后自动生效，无需手动重启"
echo ""

# 等待服务就绪后打开浏览器
sleep 4
open http://localhost:5173
