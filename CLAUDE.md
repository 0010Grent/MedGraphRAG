# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此代码仓库中工作时提供指导。

**注意：本文件请使用中文维护。**

## 项目概述

YourMed 是一个智能医疗问诊系统，使用 LangGraph 进行 Agent 编排、FastAPI 作为后端、React 19 作为前端。系统支持多轮对话分析、RAG 证据检索和风险分层。

## 常用命令

### 后端
```bash
# 安装依赖
pip install -r requirements.txt
# 或者: conda env create -f environment.yml && conda activate healthcare-agent

# 启动后端（开发模式，支持热重载）
uvicorn app.api_server:app --host 127.0.0.1 --port 8000 --reload

# 运行所有测试
pytest tests/ -v

# 运行单个测试文件
pytest tests/test_agent_answer_contract.py -v

# 运行自测脚本
python scripts/selftest_agent_v2.py
python scripts/selftest_rag.py
```

### 前端
```bash
cd frontend
npm install
npm run dev      # 开发服务器（代理 /v1 到后端）
npm run build    # 生产构建
npm run lint     # 代码检查
```

### 全栈启动
```bash
./启动脚本/dev_all.sh  # 同时启动前后端
```

## 系统架构

### LangGraph Agent 流水线 (M2)

核心对话流程是 `/app/agent/graph.py` 中的 6 节点状态机：

```
用户输入 → N1 SafetyGate → N2 MemoryUpdate → N3 TriagePlanner
                                                    ↓
                              N4 RAGRetrieve ← (需要回答时)
                                    ↓
                              N5 AnswerCompose
                                    ↓
                              N6 PersistState → 返回响应
```

- **N1 SafetyGate**：检测红旗症状，触发紧急升级
- **N2 MemoryUpdate**：从用户输入中提取结构化槽位（症状、持续时间、严重程度等）
- **N3 TriagePlanner**：决定下一步动作：`ask`（需要更多信息）、`answer`（信息充足）或 `escalate`（紧急情况）
- **N4 RAGRetrieve**：两阶段检索（向量召回 + 可选重排序）
- **N5 AnswerCompose**：生成带 `[E1][E2]...` 引用的回答，并附加免责声明
- **N6 PersistState**：将会话保存到 SQLite

### 核心模块

| 路径 | 功能 |
|------|------|
| `/app/agent/graph.py` | LangGraph 节点实现与状态转换 |
| `/app/agent/state.py` | 会话状态与槽位 Pydantic 模型 |
| `/app/agent/prompts.py` | 集中管理的提示词模板 |
| `/app/agent/storage_sqlite.py` | SQLite 会话持久化（WAL 模式） |
| `/app/rag/rag_core.py` | RAG 检索（Chroma + BCE 重排序） |
| `/app/api_server.py` | FastAPI 路由，主应用入口 |
| `/frontend/src/pages/Chat.tsx` | 主聊天界面 |
| `/frontend/src/lib/api.ts` | API 客户端（`chatV2` 函数） |

### 主要 API 端点

`POST /v1/agent/chat_v2` - 多轮 Agent 对话（推荐使用）

请求参数：`{ session_id?, user_message, top_k?, top_n?, use_rerank? }`

响应模式：
- `ask`：返回结构化追问问题，指定目标槽位
- `answer`：返回带 `[E1][E2]` 引用的回答和证据列表
- `escalate`：紧急就医建议

## 环境变量

必需：
- `DEEPSEEK_API_KEY` - DeepSeek LLM 的 API 密钥

可选：
- `RAG_USE_RERANKER=1` - 启用 BCE 重排序
- `RAG_TOP_N=30` - 一阶段召回数量
- `CHAT_SLOT_EXTRACTOR=llm|rules` - 槽位提取方式
- `TRIAGE_API_KEY` - API 鉴权密钥

## 测试

测试位于 `/tests/` 目录，使用 pytest。主要测试文件：
- `test_agent_answer_contract.py` - 引用格式验证
- `test_agent_anti_repeat.py` - 防复读机制
- `test_agent_escalate.py` - 紧急情况检测
- `test_agent_kb_qa_bypass.py` - 科普问题直接回答
- `test_rag_retrieve_contract.py` - RAG 契约测试

CI 通过 `.github/workflows/test.yml` 运行。单元测试离线执行；集成测试需要 `DEEPSEEK_API_KEY`。

## 关键约束

- 所有回答必须包含 `[E1]` 格式的引用，且必须对应真实证据
- 回答必须以免责声明结尾："不能替代医生面诊"
- 会话消息上限为 20 轮，每条最多 4000 字符
- SQLite 数据库位于 `/app/data/agent_sessions.sqlite3`
- 前端 Vite 配置将 `/v1/*` 代理到 `http://127.0.0.1:8000`
