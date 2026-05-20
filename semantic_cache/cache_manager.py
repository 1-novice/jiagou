from collections import OrderedDict
from typing import Optional, List, Tuple
from datetime import datetime, timedelta
from semantic_cache.vector_store import vector_store
from config.logging_config import logger
import threading

class LRUCache:
    def __init__(self, max_size: int = 1000):
        self.cache = OrderedDict()
        self.max_size = max_size
        self.lock = threading.Lock()

    def get(self, key: str) -> Optional[dict]:
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            return None

    def put(self, key: str, value: dict):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            self.cache[key] = value
            
            while len(self.cache) > self.max_size:
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
                logger.info(f"LRU evicted: {oldest_key}")

    def delete(self, key: str):
        with self.lock:
            if key in self.cache:
                del self.cache[key]

    def clear(self):
        with self.lock:
            self.cache.clear()

    def size(self) -> int:
        with self.lock:
            return len(self.cache)

class SemanticCacheManager:
    def __init__(self, cache_ttl: int = 3600, similarity_threshold: float = 0.9):
        self.vector_store = vector_store
        self.lru_cache = LRUCache(max_size=1000)
        self.cache_ttl = cache_ttl
        self.similarity_threshold = similarity_threshold
        self.hit_count = 0
        self.miss_count = 0
        self.lock = threading.Lock()

    def get_cache_ttl(self, task_type: str) -> int:
        task_type_ttl = {
            "text_classification": 7200,
            "information_extraction": 3600,
            "code_explanation": 1800,
            "general": 3600
        }
        return task_type_ttl.get(task_type, self.cache_ttl)

    def check_cache(self, texts: List[str], task_type: str = "general") -> Tuple[Optional[List[str]], bool]:
        try:
            with self.lock:
                cached_results, similarity = self.vector_store.search_cache(
                    texts, task_type, self.similarity_threshold
                )
                
                if cached_results:
                    self.hit_count += 1
                    logger.info(f"Cache hit: similarity={similarity:.4f}")
                    return cached_results, True
                
                self.miss_count += 1
                logger.info("Cache miss")
                return None, False
        except Exception as e:
            logger.error(f"Failed to check cache: {e}")
            return None, False

    def store_in_cache(self, texts: List[str], results: List[str], task_type: str = "general"):
        try:
            cache_id = self.vector_store.add_to_cache(texts, results, task_type)
            
            ttl = self.get_cache_ttl(task_type)
            cache_entry = {
                "cache_id": cache_id,
                "texts": texts,
                "results": results,
                "task_type": task_type,
                "created_at": datetime.utcnow(),
                "expires_at": datetime.utcnow() + timedelta(seconds=ttl)
            }
            
            self.lru_cache.put(cache_id, cache_entry)
            logger.info(f"Stored in cache with TTL: {ttl}s")
        except Exception as e:
            logger.error(f"Failed to store in cache: {e}")

    def get_cache_stats(self) -> dict:
        total_requests = self.hit_count + self.miss_count
        hit_rate = (self.hit_count / total_requests * 100) if total_requests > 0 else 0
        
        return {
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": f"{hit_rate:.2f}%",
            "lru_cache_size": self.lru_cache.size(),
            "vector_store_stats": self.vector_store.get_cache_stats()
        }

    def clear_cache(self):
        try:
            self.vector_store.clear_cache()
            self.lru_cache.clear()
            self.hit_count = 0
            self.miss_count = 0
            logger.info("Cache cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")

semantic_cache_manager = SemanticCacheManager()