# AI 智能医疗问答系统 — 项目技术说明

## 项目概述

基于 FastAPI + LangGraph + RAG 的全栈 AI 医疗问答平台。用户可通过对话界面咨询医疗问题，系统自动检索知识库并生成回答。支持多会话管理、用户权限控制、流式输出、Docker 容器化部署。

---

## 技术栈

| 层次 | 技术 | 版本 |
|------|------|------|
| 后端框架 | FastAPI + Uvicorn | ≥0.136 |
| AI Agent 编排 | LangGraph (ReAct Agent) | ≥1.1 |
| LLM 接入 | LangChain (DeepSeek / OpenAI 双供应商) | ≥1.2 |
| 向量数据库 | FAISS (cpu) | ≥1.13 |
| 嵌入模型 | BAAI/bge-m3 / moka-ai/m3e-base | — |
| 稀疏检索 | BM25 (rank_bm25) | — |
| 重排序 | Cross-Encoder (BAAI/bge-reranker) | — |
| 数据库 | SQLite (dev) / MySQL (prod) + SQLAlchemy 2.0 Async | — |
| 缓存 | Redis（可选，优雅降级） | — |
| 认证 | JWT (PyJWT) + bcrypt | — |
| 前端 | 纯静态 HTML/CSS/JS (SSE 流式) | — |
| 容器化 | Docker + docker-compose (app/mysql/redis) | — |
| 迁移 | Alembic (async) | — |
| 结构化日志 | JSON 格式日志 | — |

---

## 项目结构

```
D:\Fast\
├── app/                          # 主应用包
│   ├── main.py                   # FastAPI 入口：路由注册、中间件、生命周期
│   ├── core/                     # 核心基础设施
│   ├── api/                      # API 路由层
│   ├── services/                 # 业务逻辑层
│   ├── rag/                      # RAG 检索增强生成
│   ├── agents/                   # AI Agent 层
│   ├── database/                 # 数据库层
│   ├── schemas/                  # Pydantic 数据模型
│   ├── models/                   # 数据模型模型
│   ├── memory/                   # 对话记忆管理
│   ├── tools/                    # AI Agent 工具
│   ├── prompts/                  # YAML 提示词模板
│   └── tests/                    # 单元测试
├── static/                       # 前端静态页面
│   ├── index.html                # 主聊天页面
│   ├── rag.html                  # RAG 知识库页面
│   ├── login.html                # 登录页面
│   ├── register.html             # 注册页面
│   └── admin.html                # 管理后台页面
├── knowledgebase/                # 医疗知识库原始数据
│   ├── Data_数据/                 # 分科室医疗问答 CSV
│   ├── 样例_内科5000-6000.csv     # 内科样例数据
│   ├── 武汉地区二、三级医疗机构名单.xlsx  # 武汉医院名录
│   └── 武汉市公立医疗机构医疗服务项目价格目录.xlsx # 医疗价格目录
├── tests/                        # API 集成测试
├── alembic/                      # 数据库迁移脚本
├── docker-compose.yml            # 容器编排
├── Dockerfile                    # 应用容器化
├── pyproject.toml                # 项目元数据 + 依赖
├── pytest.ini                    # 测试配置
└── .env                          # 环境变量配置
```

---

## 模块详细说明

### 1. app/core/ — 核心基础设施

| 文件 | 功能 |
|------|------|
| `config.py` | Pydantic Settings v2 配置管理，从 `.env` 加载所有配置（LLM 供应商、数据库 DSN、JWT、CORS、路径等） |
| `security.py` | 密码哈希(bcrypt)、JWT 签发/验证、FastAPI 依赖注入（get_current_user、require_admin、optional_user） |
| `errors.py` | 结构化错误码体系（ErrorCode 枚举: 40xxx 客户端错误/50xxx 服务端错误/52xxx 外部服务错误）、AppError 异常类 |
| `response.py` | 统一响应格式（api_response/api_ok/api_error/stream 等） |
| `logger.py` | JSON 结构化日志格式化器，每行一个 JSON 对象，包含 timestamp/level/name/message/module/function/line 和自定义字段 |
| `middleware.py` | 三个中间件 + 全局异常处理器：RequestLoggingMiddleware（请求日志）、RateLimitMiddleware（Redis 滑动窗口限流，自动降级到内存）、InputValidationMiddleware（请求体大小/消息长度校验） |

### 2. app/api/ — API 路由层

| 路由 | 文件 | 端点 | 功能 |
|------|------|------|------|
| `/api/auth/*` | `auth.py` | POST /register, POST /login, GET /me | 注册、登录、当前用户信息 |
| `/api/admin/*` | `admin.py` | GET /users, PATCH /users/{id}/role, DELETE /users/{id} | 管理员用户管理 |
| `/api/conversations/*` | `conversations.py` | GET /, POST /, GET /{id}, DELETE /{id} | 对话 CRUD |
| `/api/chat/*` | `chat.py` | POST / | SSE 流式对话（核心） |
| `/api/rag/*` | `rag_routes.py` | POST /query (SSE), GET /stats | RAG 知识库查询 |
| `/api/upload/*` | `upload.py` | POST /, POST /knowledge, GET /, DELETE /{name} | 文件上传、知识库导入 |
| `/health`, `/ready` | `health.py` | GET /health, GET /ready | K8s/Docker 健康检查探针 |
| `/`, `/login`, `/rag`, `/admin` | `pages.py` | GET / | 返回静态 HTML 页面 |

**路由设计特点：** 模块化 APIRouter，统一前缀，所有路由在 `app/main.py` 中集中注册。

### 3. app/services/ — 业务逻辑层

| 文件 | 类/函数 | 功能 |
|------|---------|------|
| `chat_service.py` | ChatService | 对话消息处理：保存用户消息 → 流式调用 Agent → 保存助手回复 → Redis 短期记忆 |
| `rag_service.py` | RAGService | RAG 查询：检索文档 + 可选重排序 → LLM 生成回答 → SSE 流式返回 |
| `user_service.py` | UserService | 用户注册/登录（密码哈希验证）、用户列表/角色修改/删除（权限校验） |

**架构模式：** Service 层封装所有业务逻辑，API 路由层只做参数校验和依赖注入，符合分层设计原则。

### 4. app/database/ — 数据层

| 文件 | 功能 |
|------|------|
| `session.py` | 异步 SQLAlchemy 引擎（自动识别 SQLite/MySQL），`get_db()` session 工厂，`get_redis()` Redis 连接（出错返回 None 实现优雅降级） |
| `models.py` | ORM 模型：User（username/password_hash/role/is_active）、Conversation（id/user_id/title）、Message（conversation_id/role/content） |
| `crud.py` | 数据访问层：用户 CRUD、对话 CRUD、消息 CRUD，全是纯异步函数 |

**亮点：** `get_redis()` 返回 Optional，Redis 不可用时应用完全正常运行，仅丢失缓存功能。

### 5. app/rag/ — 检索增强生成 (RAG)

| 文件 | 功能 |
|------|------|
| `__init__.py` | RAG 公共 API：`search_knowledge()` 搜索入口、`init_knowledge_base()` 后台异步初始化、`is_ready()`/`stats()` 状态查询 |
| `embedding.py` | 嵌入模型工厂：支持多模型（m3e-base/bge-m3/bge-small-zh 等），带超时保护的模型下载（5 分钟），EmbeddingPool 单例缓存 |
| `retriever.py` | 检索器管理器：DenseRetriever（FAISS 向量检索）、BM25Retriever_（稀疏检索）、HybridRetriever（RRF 融合）、BM25 磁盘缓存 |
| `reranker.py` | Cross-Encoder 重排序：用 bge-reranker 模型对检索结果重新排序，显著提升精度 |
| `loader.py` | 知识库加载器：支持 CSV（GBK 编码）、XLSX（医疗机构名单/价格目录）、TXT 三种格式 |
| `chunking.py` | 文本分块策略：RecursiveChunker（递归字符分割）、ChineseMedicalChunker（中文医疗优化）、SemanticChunker（语义边界分割） |
| `vectorstore.py` | FAISS 向量库构建/加载：直接操作 FAISS 索引的 save/load |
| `evaluation.py` | RAG 评估指标：MRR、NDCG@K、MAP、HitRate、Precision/Recall@K + LLM-as-judge 生成质量评估 |

**检索架构（核心亮点）：**
```
用户查询 → DenseRetriever(FAISS) ─┐
                                  → HybridRetriever(RRF fusion) → ReRanker(Cross-Encoder) → LLM 生成
用户查询 → BM25Retriever ──────────┘
```

### 6. app/agents/ — AI Agent 层

| 文件 | 功能 |
|------|------|
| `medical_agent.py` | LangGraph ReAct Agent：创建 LLM 实例（DeepSeek/OpenAI 双供应商）、系统提示词（医疗助手）、工具注册（计算器/知识库/时间）、SSE 事件流式处理 |
| `planner_agent.py` | Planner-Executor 架构：`PlannerAgent.plan()` 将复杂请求分解为步骤 → `ExecutorAgent.execute_step()` 逐步执行 → 合成最终回答 |

**Agent 工作流（核心亮点）：**
```
用户输入 → System Prompt → ReAct Agent(工具调用循环)
  ├─ 调用 search_knowledge_base → 检索医疗知识库
  ├─ 调用 calculate → 数学计算
  └─ 调用 get_current_time → 获取当前时间
       ↓
流式输出: tool_start → tool_end → token → token → ... → done
```

### 7. app/tools/ — Agent 工具

| 文件 | 工具 | 功能 |
|------|------|------|
| `search_tool.py` | search_knowledge_base | 搜索医疗知识库（RAG 检索） |
| `calculator_tool.py` | calculate | 数学表达式计算 |

### 8. app/memory/ — 对话记忆

| 文件 | 功能 |
|------|------|
| `redis_memory.py` | Redis 短期记忆：存储最近 N 条消息作为快速上下文 |
| `summary_memory.py` | LLM 摘要记忆：滑动窗口 + LLM 自动摘要，长对话时压缩历史 |

### 9. app/schemas/ — 数据验证

| 文件 | 模型 |
|------|------|
| `chat.py` | ChatRequest、NewConversationRequest、RAGRequest（带字段校验） |
| `auth.py` | RegisterRequest（用户名正则、密码最小长度）、LoginRequest、UpdateRoleRequest |

### 10. 前端页面

| 页面 | 技术特点 |
|------|---------|
| `index.html` | SSE 流式渲染、marked.js Markdown 渲染、highlight.js 代码高亮、响应式侧边栏 |
| `rag.html` | RAG 知识库查询界面、上下文+回答双面板布局 |
| `login.html` | JWT Token 登录、自动重定向 |
| `register.html` | 用户注册表单 |
| `admin.html` | 用户管理 CRUD、角色切换、状态统计 |

### 11. 运维部署

| 文件 | 功能 |
|------|------|
| `Dockerfile` | Python 3.11 slim 镜像，依赖安装，uvicorn 启动 |
| `docker-compose.yml` | 三容器编排（app + MySQL 8.0 + Redis 7），健康检查、数据持久化、模型缓存 |
| `alembic/` | 异步数据库迁移，自动检测模型变更 |

---

## 项目亮点（简历用）

### 架构设计
- **分层架构**：API 路由层 / Service 业务层 / 数据访问层 清晰分离
- **多数据库支持**：一行配置切换 SQLite（开发）/ MySQL（生产）
- **Redis 优雅降级**：Redis 不可用时自动降级为内存模式，服务不中断
- **插件式 LLM 供应商**：通过配置文件在 DeepSeek / OpenAI 之间切换

### RAG 检索系统
- **混合检索**：FAISS 向量检索（语义理解） + BM25 稀疏检索（关键词精确匹配） → RRF 融合
- **重排序优化**：Cross-Encoder 对 top-N 结果重排序，显著提升最终精度
- **多策略分块**：三种切分策略（递归/中文医疗优化/语义边界）
- **非阻塞加载**：知识库后台构建，服务秒级启动

### AI Agent
- **ReAct 推理循环**：思考→行动→观察→再思考，自动决定何时检索知识库
- **SSE 流式输出**：打字机效果实时展示 Agent 推理过程（工具调用→思考→回答）
- **Planner-Executor**：复杂任务分解为子步骤逐步执行

### 工程化
- **结构化错误码**：统一错误响应格式，便于前端/客户端解析
- **JSON 日志**：每行结构化 JSON，可直接导入日志分析系统
- **健康检查**：liveness + readiness 双探针，K8s 就绪
- **Docker 容器化**：一键部署，模型缓存持久化
- **Alembic 迁移**：数据库版本控制，支持 MySQL/SQLite
