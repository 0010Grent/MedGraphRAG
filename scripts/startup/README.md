# YourMed 智能体启动教程

## 重要概念

**前端和后端是分离的，必须同时运行才能使用！**

```
┌─────────────────┐         ┌─────────────────┐
│   前端 (React)   │ ──────> │   后端 (FastAPI) │
│ localhost:5173  │  HTTP   │ localhost:8000  │
│   用户界面       │         │  AI + RAG 服务   │
└─────────────────┘         └─────────────────┘
```

- **后端**：运行 AI 模型、向量检索、对话逻辑（必须先启动）
- **前端**：只是网页界面，所有智能功能都依赖后端

---

## 日常启动步骤

### 方式一：快速启动（推荐）

**打开两个终端窗口：**

**终端 1 - 启动后端：**
```bash
cd /Users/mac/Desktop/YourMed
conda activate healthcare-agent
export KMP_DUPLICATE_LIB_OK=TRUE
uvicorn app.api_server:app --host 127.0.0.1 --port 8000
```

**终端 2 - 启动前端：**
```bash
cd /Users/mac/Desktop/YourMed/frontend
npm run dev
```

**然后打开浏览器访问：** http://localhost:5173

---

### 方式二：一键启动脚本（推荐）

项目已包含以下脚本，可直接使用：

| 脚本 | 功能 | 使用场景 |
|------|------|----------|
| `start_all.sh` | 一键启动前后端 | 日常使用，自动打开浏览器 |
| `start_backend.sh` | 仅启动后端 | 分开启动时使用 |
| `start_frontend.sh` | 仅启动前端 | 分开启动时使用 |
| `dev_backend.sh` | 开发模式启动后端 | 开发时使用，自动重载 |
| `restart_backend.sh` | 重启后端 | 修改后端代码后 |
| `restart_frontend.sh` | 重启前端 | 前端异常时使用 |
| `stop_all.sh` | 停止所有服务 | 关闭项目时 |

**使用方法：**

```bash
cd /Users/mac/Desktop/YourMed

# 一键启动（最简单）
./start_all.sh

# 或分别启动
./start_backend.sh   # 终端1
./start_frontend.sh  # 终端2
```

**开发模式（推荐开发时使用）：**
```bash
./dev_backend.sh     # 后端自动重载，修改 Python 代码后自动重启
./start_frontend.sh  # 前端本身支持热更新
```

---

## 验证服务是否正常

| 检查项 | 方法 | 预期结果 |
|--------|------|----------|
| 后端健康 | 浏览器打开 http://127.0.0.1:8000/health | `{"status":"ok"}` |
| RAG 状态 | 浏览器打开 http://127.0.0.1:8000/v1/rag/stats | 显示 count: 801506 |
| 前端界面 | 浏览器打开 http://localhost:5173 | 显示对话界面 |

---

## 修改代码后如何重启测试

### 修改前端代码（React/TypeScript）

**不需要重启！** Vite 支持热更新（Hot Module Replacement）

- 保存文件后，浏览器会自动刷新
- 如果没有自动刷新，手动按 `Cmd+R` 刷新页面即可
- 如果热更新失败，运行 `./restart_frontend.sh`

### 修改后端代码（Python）

**方式一：使用重启脚本**
```bash
./restart_backend.sh
```

**方式二：使用开发模式（推荐）**
```bash
./dev_backend.sh
```
开发模式下，修改 Python 文件会自动重启服务，无需手动操作。

**方式三：手动重启**
1. 在后端终端按 `Ctrl+C` 停止服务
2. 重新运行 `./start_backend.sh`

---

## 常见问题

### Q: 只打开 http://localhost:5173 能用吗？

**不能！** 前端只是界面，必须后端也在运行才能进行对话。

如果后端没启动，你会看到：
- 对话发送后无响应
- 控制台显示网络错误（Failed to fetch）

### Q: 后端启动报错 `ModuleNotFoundError: No module named 'app'`

确保在项目根目录下运行：
```bash
cd /Users/mac/Desktop/YourMed   # 必须在这个目录
uvicorn app.api_server:app ...
```

### Q: 端口被占用怎么办？

**查找并杀死占用进程：**
```bash
# 查看 8000 端口占用
lsof -i :8000
# 杀死进程（替换 PID）
kill -9 <PID>

# 查看 5173 端口占用
lsof -i :5173
kill -9 <PID>
```

### Q: conda 环境没激活怎么办？

```bash
# 先初始化 conda
source ~/anaconda3/etc/profile.d/conda.sh
# 或
source /opt/anaconda3/etc/profile.d/conda.sh

# 然后激活环境
conda activate healthcare-agent
```

### Q: RAG 显示 count=0？

向量库文件可能没有正确放置。确认以下文件存在：
```
/Users/mac/Desktop/YourMed/app/rag/kb_store/
├── chroma.sqlite3          (~3.9GB)
├── 5fea1095-6839-.../      (索引目录)
└── ingest_progress.json
```

---

## 停止服务

**使用脚本（推荐）：**
```bash
./stop_all.sh
```

**手动停止：**
- **停止后端**：在后端终端按 `Ctrl+C`
- **停止前端**：在前端终端按 `Ctrl+C`

---

## 完整启动检查清单

- [ ] 后端终端：已 cd 到 `/Users/mac/Desktop/YourMed`
- [ ] 后端终端：已激活 `healthcare-agent` 环境
- [ ] 后端终端：uvicorn 显示 "Uvicorn running on http://127.0.0.1:8000"
- [ ] 前端终端：npm run dev 显示 "Local: http://localhost:5173/"
- [ ] 浏览器：http://127.0.0.1:8000/health 返回 ok
- [ ] 浏览器：http://localhost:5173 显示对话界面
- [ ] 测试：发送一条消息，能收到 AI 回复
