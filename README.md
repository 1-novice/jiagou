# LLaMA-Factory Inference Service

基于 LLaMA-Factory API 的推理服务，支持任务队列、语义缓存和智能路由。

## 功能特性

- **分布式推理**: 基于 Redis 消息队列实现异步任务分发
- **语义缓存**: 使用 Milvus 向量数据库实现智能缓存
- **智能路由**: 根据请求复杂度自动选择模型
- **高性能**: 支持批量请求处理和并发推理
- **可监控**: 集成 Prometheus 指标监控

## 技术栈

| 组件 | 技术 | 版本 |
|------|------|------|
| API 网关 | FastAPI | ^0.104 |
| 消息队列 | Redis | ^5.0 |
| 向量数据库 | Milvus | ^2.3 |
| 向量化模型 | text2vec-base-chinese | - |
| 推理后端 | LLaMA-Factory | - |
| 监控 | Prometheus | ^0.19 |

## 快速开始

### 环境要求

- Python 3.10+
- Docker & Docker Compose
- Poetry（依赖管理）

### 安装依赖

```bash
poetry install
```

### 启动依赖服务

```bash
# 启动 Milvus（包含 etcd 和 MinIO）
docker-compose up -d

# 启动 Redis
docker run -d --name redis -p 6379:6379 redis:7-alpine
```

### 启动 LLaMA-Factory API

```bash
# 假设 LLaMA-Factory 已安装在 D:\qwenmodel
cd D:\qwenmodel
python -m llamafactory.server.api --model_name_or_path qwen2.5-7b-instruct --port 8080
```

### 启动服务

```bash
# 启动 API Gateway（终端1）
poetry run python start_api.py

# 启动 Inference Worker（终端2）
poetry run python start_worker.py
```

## API 使用

### 发送推理请求

```bash
curl -X POST http://localhost:8000/api/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "texts": ["什么是人工智能？", "Python 是什么？"],
    "task_type": "general",
    "max_length": 512,
    "temperature": 0.7
  }'
```

### 响应示例

```json
{
  "request_id": "abc123",
  "status": "completed",
  "results": [
    "人工智能是..."
  ],
  "cache_hit": false,
  "similarity": 0.0,
  "latency_ms": 1500
}
```

### 检查缓存统计

```bash
curl http://localhost:8000/api/v1/cache/stats
```

## 项目结构

```
.
├── api_gateway/          # API 网关层
│   ├── main.py           # FastAPI 应用入口
│   └── schemas.py        # Pydantic 数据模型
├── llm_services/         # LLM 服务层
│   └── llamafactory_client.py  # LLaMA-Factory API 客户端
├── semantic_cache/       # 语义缓存模块
│   ├── vector_store.py   # Milvus 向量存储
│   └── cache_manager.py  # 缓存管理器
├── routing/              # 智能路由模块
│   ├── model_router.py   # 模型路由
│   └── complexity_classifier.py  # 复杂度分类器
├── worker/               # 工作进程
│   ├── main.py           # Worker 入口
│   └── inference_worker.py  # 推理工作器
├── message_queue/        # 消息队列
│   └── redis_client.py   # Redis 客户端
├── config/               # 配置
│   ├── settings.py       # 应用配置
│   └── logging_config.py # 日志配置
├── tests/                # 测试
└── docker-compose.yml    # Milvus 部署配置
```

## 配置说明

### 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| API_HOST | 0.0.0.0 | API 监听地址 |
| API_PORT | 8000 | API 监听端口 |
| REDIS_HOST | localhost | Redis 地址 |
| REDIS_PORT | 6379 | Redis 端口 |
| MILVUS_HOST | localhost | Milvus 地址 |
| MILVUS_PORT | 19530 | Milvus 端口 |
| MILVUS_COLLECTION_NAME | inference_cache | 集合名称 |
| EMBEDDING_MODEL_PATH | D:\models\shibing624_text2vec-base-chinese | 向量化模型路径 |
| LLAMAFACTORY_API_URL | http://localhost:8080/v1/chat/completions | LLaMA-Factory API 地址 |
| WORKER_COUNT | 1 | Worker 进程数 |

### 配置文件

配置文件位于 `config/settings.py`，支持通过环境变量覆盖。

## 运行测试

```bash
poetry run pytest tests/
```

## 性能基准测试

```bash
poetry run python run_benchmark.py
```

## 许可证

MIT License

## 贡献

欢迎提交 Issue 和 Pull Request！