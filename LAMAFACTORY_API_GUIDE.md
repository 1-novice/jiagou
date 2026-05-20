# LLaMA-Factory API 服务配置说明

## 功能说明

本系统支持使用 LLaMA-Factory 启动的本地模型 API 服务作为推理后端，**优先级最高**。

## 端口配置说明

- **本项目API网关**：8000端口
- **LLaMA-Factory API**：8001端口（避免冲突）

## 配置参数

在 `config/settings.py` 中配置：

```python
LLAMAFACTORY_API_URL: str = "http://localhost:8001/v1/chat/completions"
LLAMAFACTORY_API_KEY: str = "EMPTY"
LLAMAFACTORY_MODEL_NAME: str = "qwen2.5-7b-instruct"
LLAMAFACTORY_API_TIMEOUT: int = 120
USE_LLAMAFACTORY_API: bool = True  # 启用/禁用 API 模式
```

## 使用方法

### 1. 启动 LLaMA-Factory API 服务（端口8001）

首先需要使用 LLaMA-Factory 启动模型 API 服务：

```bash
# 使用 LLaMA-Factory 启动 API 服务
cd /path/to/LLaMAFactory
python src/llamafactory/api/app.py \
    --model_name_or_path /path/to/your/model \
    --template qwen2 \
    --quantization_bit 4 \
    --port 8001
```

**注意**：端口必须设置为 8001，与本项目配置保持一致。

支持的模板类型：
- `qwen2` - Qwen 系列
- `llama3` - Llama 3
- `chatglm3` - ChatGLM3
- `baichuan2` - 百川2

### 2. 启动本项目 API 网关（端口8000）

```bash
python start_api.py
```

### 3. 启动 Worker

```bash
python start_worker.py
```

启动时会自动检测：
1. 如果 `USE_LLAMAFACTORY_API=True`，检查 API 服务是否可用
2. API 可用 → 使用 LLaMA-Factory API
3. API 不可用 → 回退到直接加载模型

## 端口分配

```
┌──────────────────────┬─────────┐
│ 服务                 │ 端口    │
├──────────────────────┼─────────┤
│ 本项目API网关        │ 8000    │
├──────────────────────┼─────────┤
│ LLaMA-Factory API    │ 8001    │
├──────────────────────┼─────────┤
│ Redis                │ 6379    │
└──────────────────────┴─────────┘
```

## 优先级说明

```
┌─────────────────────────────┐
│  LLaMA-Factory API (最高)   │
├─────────────────────────────┤
│  直接加载本地模型            │
├─────────────────────────────┤
│  (其他方式...)              │
└─────────────────────────────┘
```

## 环境变量配置

可以通过环境变量覆盖配置：

```bash
# 启用/禁用 API 模式
set USE_LLAMAFACTORY_API=true

# 自定义 API 地址
set LLAMAFACTORY_API_URL=http://localhost:8001/v1/chat/completions

# 自定义模型名称
set LLAMAFACTORY_MODEL_NAME=qwen2.5-7b-instruct

# API 超时时间（秒）
set LLAMAFACTORY_API_TIMEOUT=120
```

## 注意事项

1. **端口必须区分**：确保两个服务使用不同端口
   - 本项目API：8000
   - LLaMA-Factory API：8001
2. **LLaMA-Factory API 必须先启动**：Worker 启动时会检查 API 可用性
3. **模型名称一致性**：`LLAMAFACTORY_MODEL_NAME` 必须与 LLaMA-Factory 启动时使用的模型名称一致
4. **回退机制**：如果 API 不可用，系统会自动回退到直接加载模型

## 测试 API 可用性

```python
from llm_services.llamafactory_client import llamafactory_client

# 检查 API 是否可用
is_available = llamafactory_client.check_availability()
print(f"API Available: {is_available}")
```
