import requests
from typing import List, Optional
from config.settings import settings
from config.logging_config import logger

class LLaMAFactoryAPIClient:
    def __init__(self):
        self.api_url = settings.LLAMAFACTORY_API_URL
        self.api_key = settings.LLAMAFACTORY_API_KEY
        self.model_name = settings.LLAMAFACTORY_MODEL_NAME
        self.timeout = settings.LLAMAFACTORY_API_TIMEOUT
        self._available = None

    def check_availability(self) -> bool:
        if self._available is not None:
            return self._available
        
        try:
            docs_url = self.api_url.replace("/v1/chat/completions", "/docs")
            response = requests.get(docs_url, timeout=5)
            self._available = response.status_code == 200
        except:
            try:
                response = requests.post(
                    self.api_url,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1
                    },
                    timeout=5
                )
                self._available = response.status_code == 200
            except Exception as e:
                logger.warning(f"LLaMA-Factory API not available: {e}")
                self._available = False
        
        logger.info(f"LLaMA-Factory API available: {self._available}")
        return self._available

    def generate(self, texts: List[str], max_length: int = 512, temperature: float = 0.7) -> List[str]:
        if not self.check_availability():
            raise RuntimeError("LLaMA-Factory API is not available")
        
        try:
            results = []
            
            for text in texts:
                messages = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": text}
                ]
                
                payload = {
                    "model": self.model_name,
                    "messages": messages,
                    "max_tokens": max_length,
                    "temperature": temperature,
                    "do_sample": True
                }
                
                headers = {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json"
                }
                
                response = requests.post(
                    self.api_url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout
                )
                
                if response.status_code == 200:
                    response_data = response.json()
                    generated_text = response_data["choices"][0]["message"]["content"]
                    results.append(generated_text.strip())
                else:
                    logger.error(f"API request failed with status {response.status_code}: {response.text}")
                    raise RuntimeError(f"API request failed: {response.status_code}")
            
            return results
            
        except requests.exceptions.Timeout:
            logger.error("LLaMA-Factory API request timeout")
            raise RuntimeError("LLaMA-Factory API request timeout")
        except Exception as e:
            logger.error(f"LLaMA-Factory API request failed: {e}")
            raise RuntimeError(f"LLaMA-Factory API request failed: {e}")

    def reset_availability(self):
        self._available = None

llamafactory_client = LLaMAFactoryAPIClient()
