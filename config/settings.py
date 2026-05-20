import os

class Settings:
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", 8000))
    API_TIMEOUT: int = int(os.getenv("API_TIMEOUT", 30))
    
    REDIS_HOST: str = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT: int = int(os.getenv("REDIS_PORT", 6379))
    REDIS_DB: int = int(os.getenv("REDIS_DB", 0))
    REDIS_QUEUE_NAME: str = os.getenv("REDIS_QUEUE_NAME", "inference_queue")
    REDIS_RESULT_PREFIX: str = os.getenv("REDIS_RESULT_PREFIX", "result:")
    MESSAGE_EXPIRE_TIME: int = int(os.getenv("MESSAGE_EXPIRE_TIME", 3600))
    MAX_QUEUE_SIZE: int = int(os.getenv("MAX_QUEUE_SIZE", 10000))
    
    MODEL_CACHE_DIR: str = os.getenv("MODEL_CACHE_DIR", "./models")
    BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", 8))
    
    WORKER_COUNT: int = int(os.getenv("WORKER_COUNT", 1))
    MAX_TEXT_LENGTH: int = int(os.getenv("MAX_TEXT_LENGTH", 2048))
    MAX_BATCH_REQUESTS: int = int(os.getenv("MAX_BATCH_REQUESTS", 64))
    
    LLAMAFACTORY_API_URL: str = os.getenv("LLAMAFACTORY_API_URL", "http://localhost:8080/v1/chat/completions")
    LLAMAFACTORY_API_KEY: str = os.getenv("LLAMAFACTORY_API_KEY", "EMPTY")
    LLAMAFACTORY_MODEL_NAME: str = os.getenv("LLAMAFACTORY_MODEL_NAME", "qwen2.5-7b-instruct")
    LLAMAFACTORY_API_TIMEOUT: int = int(os.getenv("LLAMAFACTORY_API_TIMEOUT", 600))
    
    EMBEDDING_MODEL_PATH: str = os.getenv("EMBEDDING_MODEL_PATH", "D:\\models\\shibing624_text2vec-base-chinese")
    
    MILVUS_HOST: str = os.getenv("MILVUS_HOST", "localhost")
    MILVUS_PORT: int = int(os.getenv("MILVUS_PORT", 19530))
    MILVUS_COLLECTION_NAME: str = os.getenv("MILVUS_COLLECTION_NAME", "inference_cache")
    MILVUS_DIM: int = int(os.getenv("MILVUS_DIM", 768))

settings = Settings()
