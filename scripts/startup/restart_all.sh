#!/bin/bash
# YourMed 一键重启脚本（前后端同时重启）
# 使用方法: ./restart_all.sh
# 适用于修改代码后快速重启测试

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo "  YourMed 一键重启"
echo "=========================================="

# 停止后端
BACKEND_PID=$(lsof -ti :8000)
if [ -n "$BACKEND_PID" ]; then
    echo "停止后端服务 (PID: $BACKEND_PID)..."
    kill -9 $BACKEND_PID 2>/dev/null
    echo "后端已停止"
else
    echo "后端未运行"
fi

# 停止前端
FRONTEND_PID=$(lsof -ti :5173)
if [ -n "$FRONTEND_PID" ]; then
    echo "停止前端服务 (PID: $FRONTEND_PID)..."
    kill -9 $FRONTEND_PID 2>/dev/null
    echo "前端已停止"
else
    echo "前端未运行"
fi

echo ""
echo "重新启动服务..."

# 在新终端窗口启动后端（开发模式，自动重载）
osascript -e "tell application \"Terminal\" to do script \"cd '$SCRIPT_DIR' && ./dev_backend.sh\""

# 等待后端启动
sleep 3

# 在新终端窗口启动前端
osascript -e "tell application \"Terminal\" to do script \"cd '$SCRIPT_DIR' && ./start_frontend.sh\""

echo ""
echo "重启完成！"
echo "- 后端: http://127.0.0.1:8000 (开发模式，自动重载)"
echo "- 前端: http://localhost:5173"
echo ""

# 等待服务就绪后刷新浏览器
sleep 4
osascript -e 'tell application "System Events" to keystroke "r" using command down' 2>/dev/null || open http://localhost:5173
