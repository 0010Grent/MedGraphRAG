# MedGraphRAG - 智能医疗问诊系统

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61dafb.svg)](https://react.dev/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agent-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> 基于 LangGraph 状态机的智能医疗问诊 Agent，支持多轮对话、RAG 证据检索、风险分层与就医建议。

---

## 核心亮点

- **多轮智能问诊** - LangGraph 状态机驱动，结构化槽位追问，最多 2 轮即可收集完整信息
- **RAG 证据检索** - 两阶段检索（向量召回 + CrossEncoder 重排序），回答必须引用真实证据
- **四级风险分层** - `EMERGENCY_NOW` / `URGENT_24H` / `ROUTINE` / `SELF_CARE`
- **安全护栏** - 红旗症状检测、三链条安全审查、防复读机制
- **现代化前端** - React 19 + TypeScript，三栏布局，实时调试追踪

---

## 功能演示

### 三栏布局界面

<p align="center">
  <img src="docs/images/fig7_tripane_layout.png" alt="三栏布局界面" width="800"/>
</p>

> 左侧对话区 | 中间追问面板 | 右侧证据引用面板

### 完整对话流程

<p align="center">
  <img src="docs/images/fig14_full_conversation.png" alt="完整对话流程" width="800"/>
</p>

> 从症状描述到诊断建议的完整多轮对话

### 证据引用面板

<p align="center">
  <img src="docs/images/fig13_evidence_panel.png" alt="证据引用面板" width="600"/>
</p>

> 回答中的 `[E1]` `[E2]` 引用可追溯到具体知识库证据

### 紧急升级提示

<p align="center">
  <img src="docs/images/fig15_emergency_escalate.png" alt="紧急升级提示" width="600"/>
</p>

> 检测到红旗症状时自动触发紧急就医建议

---

## 系统架构

<p align="center">
  <img src="docs/images/fig1_architecture.png" alt="系统架构图" width="800"/>
</p>

### 架构说明

| 层级 | 模块 | 职责 |
|------|------|------|
| **前端** | React + Vite | 用户交互、对话展示、证据面板 |
| **API 层** | FastAPI | RESTful 接口、鉴权、请求路由 |
| **Agent 层** | LangGraph | 状态机编排、多轮对话管理 |
| **RAG 层** | Chroma + Reranker | 向量检索、语义重排序 |
| **分诊层** | Triage Engine | 风险评估、红旗检测 |

---

## Agent 状态机

<p align="center">
  <img src="docs/images/fig2_state_machine.png" alt="Agent状态机" width="700"/>
</p>

### 节点说明

```
用户输入
    ↓
[N1 SafetyGate] ─── 检测红旗症状 → 严重时直接升级
    ↓
[N2 MemoryUpdate] ─ LLM 槽位抽取 + 合并历史
    ↓
[N3 TriagePlanner] ─ 决策：ask / answer / escalate
    ↓
[如需回答]
    ├─ [N4 RAGRetrieve] ── 检索证据
    ├─ [N5 AnswerCompose] ─ 生成带引用的诊断
    └─ [N6 PersistState] ── 持久化到 SQLite
    ↓
返回结果
```

### 槽位结构 (Slots)

| 类型 | 槽位 | 说明 |
|------|------|------|
| **必需** | `symptoms`, `duration` | 症状列表、持续时长 |
| **基础** | `age`, `sex`, `severity` | 年龄、性别、严重程度 |
| **补充** | `fever`, `location`, `pregnancy` | 发热、部位、妊娠状态 |
| **病史** | `meds`, `allergy`, `history`, `red_flags` | 用药、过敏、既往史、红旗症状 |

---

## 风险分层

<p align="center">
  <img src="docs/images/fig5_triage_levels.png" alt="风险分层" width="600"/>
</p>

| 等级 | 标识 | 处理方式 |
|------|------|----------|
| **紧急** | `EMERGENCY_NOW` | 立即就医，拨打 120 |
| **急诊** | `URGENT_24H` | 24 小时内就诊 |
| **常规** | `ROUTINE` | 预约门诊 |
| **自护** | `SELF_CARE` | 居家观察，提供建议 |

---

## 技术栈

### 后端

| 模块 | 技术 | 版本 |
|------|------|------|
| Web 框架 | FastAPI + Uvicorn | 0.100+ |
| Agent 编排 | LangGraph | 0.2+ |
| LLM 接入 | LangChain + DeepSeek API | - |
| 向量检索 | Chroma + BCE Embedding | - |
| 重排序 | CrossEncoder (sentence-transformers) | - |
| 会话存储 | SQLite (WAL 模式) | - |

### 前端

| 模块 | 技术 | 版本 |
|------|------|------|
| UI 框架 | React + TypeScript | 19 |
| 构建工具 | Vite + SWC | 6+ |
| 样式 | 自定义 CSS | - |
| 状态管理 | React Hooks | - |

---

## 快速开始

### 前置条件

- Python 3.10+
- Node.js 18+
- (可选) Miniconda/Anaconda

### 1. 克隆仓库

```bash
git clone https://github.com/YOUR_USERNAME/MedGraphRAG.git
cd MedGraphRAG
```

### 2. 安装后端依赖

```bash
# 使用 Conda (推荐)
conda env create -f environment.yml
conda activate healthcare-agent

# 或使用 pip
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env` 填写 API 密钥：

```bash
DEEPSEEK_API_KEY=sk-xxx   # 必填
```

### 4. 启动后端

```bash
uvicorn app.api_server:app --host 127.0.0.1 --port 8000
```

验证：访问 http://127.0.0.1:8000/health 应返回 `{"status":"ok"}`

### 5. 启动前端

```bash
cd frontend
npm install
npm run dev
```

访问：http://127.0.0.1:5173/

### 一键启动 (可选)

```bash
# macOS/Linux
./scripts/startup/start_all.sh

# 仅后端
./scripts/startup/start_backend.sh

# 仅前端
./scripts/startup/start_frontend.sh
```

---

## HTTP API

| 端点 | 方法 | 说明 |
|------|------|------|
| `/health` | GET | 健康检查 |
| `/v1/triage` | POST | 单次分诊 (M0) |
| `/v1/chat` | POST | 多轮会话 (M0 + LangGraph) |
| `/v1/agent/chat_v2` | POST | Agent 多轮会话 (推荐) |
| `/v1/rag/retrieve` | POST | 独立检索接口 |
| `/v1/rag/stats` | GET | RAG 系统统计 |

### 请求示例

```bash
curl -X POST http://127.0.0.1:8000/v1/agent/chat_v2 \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": null,
    "user_message": "我头痛两天了",
    "top_k": 5,
    "use_rerank": true
  }'
```

### 响应示例

```json
{
  "session_id": "abc123",
  "mode": "ask",
  "ask_text": "为了更好地帮助您，请补充以下信息：",
  "questions": [
    {
      "slot": "duration",
      "question": "头痛持续多长时间了？",
      "type": "text"
    }
  ],
  "slots": {"symptoms": ["头痛"]},
  "trace": {"node_order": ["N1", "N2", "N3"]}
}
```

---

## 项目结构

```
MedGraphRAG/
├── app/                          # 后端代码
│   ├── api_server.py             # FastAPI 主应用
│   ├── triage_service.py         # M0 分诊引擎
│   ├── triage_protocol.py        # 分诊输出协议
│   ├── config_llm.py             # LLM 配置
│   ├── agent/                    # M2 Agent 编排层
│   │   ├── router.py             # /v1/agent/chat_v2 路由
│   │   ├── graph.py              # LangGraph 状态机
│   │   ├── state.py              # 会话状态定义
│   │   ├── prompts.py            # 提示词管理
│   │   └── storage_sqlite.py     # SQLite 会话存储
│   └── rag/                      # M1 RAG 检索层
│       ├── rag_core.py           # Chroma + Reranker
│       ├── retriever.py          # 检索封装
│       └── ingest_kb.py          # 知识库入库
├── frontend/                     # 前端代码
│   ├── src/
│   │   ├── pages/Chat.tsx        # 主聊天页面
│   │   ├── components/           # UI 组件
│   │   ├── types/agent.ts        # TypeScript 类型
│   │   └── lib/api.ts            # API 客户端
│   └── vite.config.ts
├── scripts/                      # 脚本
│   ├── startup/                  # 启动脚本
│   └── data_processing/          # 数据处理
├── tests/                        # 测试用例
├── docs/                         # 文档
│   └── images/                   # README 图片
├── environment.yml               # Conda 环境
├── requirements.txt              # Pip 依赖
└── .env.example                  # 环境变量模板
```

---

## 数据集

<p align="center">
  <img src="docs/images/department_distribution.png" alt="科室分布" width="600"/>
</p>

### 数据来源

| 数据集 | 类型 | 说明 |
|--------|------|------|
| MedDG | 对话 | 医患多轮对话数据 |
| cMedQA2 | 问答 | 中文医疗问答 |
| 自建知识库 | 文档 | 疾病百科、用药指南 |

### 数据处理

```bash
# 编码统一
python scripts/data_processing/unify_encoding.py

# 多源合并
python scripts/data_processing/merge_to_csv.py
```

详见 [data/README.md](data/README.md)

---

## 测试

```bash
# 运行所有测试
pytest

# 运行特定测试
pytest tests/test_agent_graph_trace.py -v

# 查看覆盖率
pytest --cov=app --cov-report=html
```

### 测试用例

| 测试文件 | 覆盖内容 |
|----------|----------|
| `test_agent_answer_contract.py` | 回答格式契约 |
| `test_agent_anti_repeat.py` | 防复读机制 |
| `test_agent_escalate.py` | 紧急升级逻辑 |
| `test_agent_graph_trace.py` | 状态机追踪 |
| `test_rag_retrieve_contract.py` | RAG 检索契约 |
| `test_api_auth.py` | API 鉴权 |

---

## 环境变量

### LLM 配置

| 变量 | 必填 | 说明 |
|------|------|------|
| `DEEPSEEK_API_KEY` | 是 | DeepSeek API 密钥 |
| `DEEPSEEK_BASE_URL` | 否 | API 地址 (默认官方) |
| `DEEPSEEK_MODEL` | 否 | 模型名 (默认 deepseek-chat) |

### RAG 配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `RAG_USE_RERANKER` | 1 | 启用重排序 |
| `RAG_EMBED_MODEL` | bce-embedding-base_v1 | Embedding 模型 |
| `RAG_TOP_N` | 30 | 一阶段召回数 |

### API 配置

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `TRIAGE_API_KEY` | - | API 鉴权密钥 (可选) |
| `ALLOW_FAST_MODE` | 0 | 允许 fast 模式 |

---

## 安全与隐私

- API Key 存放于本地 `.env`，不提交到仓库
- 日志仅记录查询前 100 字符或哈希值
- 会话原始文本默认不落盘
- `fast` 模式仅限 localhost，生产环境强制 `safe` 模式

---

## 文档索引

| 文档 | 说明 |
|------|------|
| [BACKEND_API.md](docs/BACKEND_API.md) | API 接口详细文档 |
| [BACKEND_SYSTEM_SPEC.md](docs/BACKEND_SYSTEM_SPEC.md) | 系统设计规格 |
| [BACKEND_DEPLOY_RUNBOOK.md](docs/BACKEND_DEPLOY_RUNBOOK.md) | 部署运维手册 |
| [BACKEND_EVAL.md](docs/BACKEND_EVAL.md) | 评估方法 |
| [README_RAG_SERVICE.md](app/rag/README_RAG_SERVICE.md) | RAG 服务说明 |
| [README_M2_LANGGRAPH.md](app/agent/README_M2_LANGGRAPH.md) | Agent 设计文档 |

---

## 贡献指南

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 提交 Pull Request

---

## 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件

---

## 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - LLM 应用框架
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent 状态机
- [Chroma](https://github.com/chroma-core/chroma) - 向量数据库
- [DeepSeek](https://www.deepseek.com/) - LLM API 服务
- [MedDG](https://github.com/lwgkzl/MedDG) - 医疗对话数据集
