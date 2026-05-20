from typing import List
from llm_services.llamafactory_client import llamafactory_client
from config.logging_config import logger

class ModelRouter:
    def __init__(self):
        self._initialized = False

    def _ensure_initialized(self):
        if not self._initialized:
            if not llamafactory_client.check_availability():
                raise RuntimeError("LLaMA-Factory API is not available")
            logger.info("LLaMA-Factory API connected successfully")
            self._initialized = True

    def route_and_generate(self, texts: List[str], task_type: str, max_length: int = 512, temperature: float = 0.7) -> List[str]:
        self._ensure_initialized()
        logger.info(f"Generating via LLaMA-Factory API for {len(texts)} texts, task_type: {task_type}")
        return llamafactory_client.generate(texts, max_length, temperature)

    def preload_models(self):
        self._ensure_initialized()
        logger.info("LLaMA-Factory API is ready, no models need to be preloaded")

model_router = ModelRouter()
