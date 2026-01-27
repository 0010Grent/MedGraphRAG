#!/bin/bash
# YourMed 一键启动脚本（同时启动前后端）
# 使用方法: ./start_all.sh
# 会打开两个新的终端窗口

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=========================================="
echo "  YourMed 一键启动"
echo "  将打开两个终端窗口..."
echo "=========================================="

# 在新终端窗口启动后端
osascript -e "tell application \"Terminal\" to do script \"cd '$SCRIPT_DIR' && ./start_backend.sh\""

# 等待后端启动
sleep 3

# 在新终端窗口启动前端
osascript -e "tell application \"Terminal\" to do script \"cd '$SCRIPT_DIR' && ./start_frontend.sh\""

echo ""
echo "启动完成！"
echo "- 后端: http://127.0.0.1:8000"
echo "- 前端: http://localhost:5173"
echo ""
echo "等待服务就绪后，打开浏览器访问前端地址"

# 等待几秒后自动打开浏览器
sleep 5
open http://localhost:5173
