from config.logging_config import logger
from llm_services.llamafactory_client import llamafactory_client

class ModelLoader:
    def __init__(self):
        self._initialized = False
        self.model = None

    def is_ready(self) -> bool:
        return self._initialized

    def _ensure_initialized(self):
        if not self._initialized:
            if not llamafactory_client.check_availability():
                raise RuntimeError("LLaMA-Factory API is not available")
            logger.info("LLaMA-Factory API connected successfully")
            self._initialized = True
            self.model = "llamafactory_api"

    def load_model(self):
        self._ensure_initialized()
        logger.info("LLaMA-Factory API mode enabled, no local model to load")
        return True

    def generate(self, texts: list, max_length: int = 512, temperature: float = 0.7) -> list:
        self._ensure_initialized()
        logger.info(f"Generating via LLaMA-Factory API for {len(texts)} texts")
        return llamafactory_client.generate(texts, max_length, temperature)

model_loader = ModelLoader()
