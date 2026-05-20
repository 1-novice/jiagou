from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Tuple, Optional
from config.settings import settings
from config.logging_config import logger
import hashlib
import json


class VectorStore:
    def __init__(self):
        self.collection = None
        self.embedding_model = None
        self._initialize()

    def _initialize(self):
        try:
            connections.connect(host=settings.MILVUS_HOST, port=settings.MILVUS_PORT)
            logger.info("Connected to Milvus successfully")

            self._create_collection()
            logger.info("Vector store initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise

    def _create_collection(self):
        collection_name = settings.MILVUS_COLLECTION_NAME

        if utility.has_collection(collection_name):
            self.collection = Collection(collection_name)
            logger.info(f"Collection {collection_name} already exists")
        else:
            fields = [
                FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=200),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=settings.MILVUS_DIM),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=10000),
                FieldSchema(name="results", dtype=DataType.VARCHAR, max_length=10000),
                FieldSchema(name="task_type", dtype=DataType.VARCHAR, max_length=100),
                FieldSchema(name="texts_json", dtype=DataType.VARCHAR, max_length=10000)
            ]

            schema = CollectionSchema(fields, description="Inference cache collection")
            self.collection = Collection(name=collection_name, schema=schema)

            index_params = {
                "index_type": "IVF_FLAT",
                "metric_type": "IP",
                "params": {"nlist": 128}
            }
            self.collection.create_index(field_name="embedding", index_params=index_params)
            logger.info(f"Created collection {collection_name} with index")

        self.collection.load()

    def load_embedding_model(self):
        try:
            self.embedding_model = SentenceTransformer(settings.EMBEDDING_MODEL_PATH)
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        if not self.embedding_model:
            self.load_embedding_model()

        try:
            embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            logger.error(f"Failed to encode texts: {e}")
            raise

    def add_to_cache(self, texts: List[str], results: List[str], task_type: str = "general") -> str:
        try:
            cache_id = hashlib.md5(
                json.dumps({"texts": texts, "task_type": task_type}, sort_keys=True).encode()
            ).hexdigest()

            texts_combined = " || ".join(texts)
            embeddings = self.encode_texts([texts_combined])

            data = [
                [cache_id],
                [embeddings[0].tolist()],
                [texts_combined],
                [json.dumps(results)],
                [task_type],
                [json.dumps(texts)]
            ]

            self.collection.insert(data)
            self.collection.flush()

            logger.info(f"Added to cache: {cache_id}")
            return cache_id
        except Exception as e:
            logger.error(f"Failed to add to cache: {e}")
            raise

    def search_cache(self, texts: List[str], task_type: str = "general", threshold: float = 0.9) -> Tuple[Optional[List[str]], float]:
        try:
            if self.collection.num_entities == 0:
                return None, 0.0

            texts_combined = " || ".join(texts)
            query_embedding = self.encode_texts([texts_combined])

            search_params = {
                "metric_type": "IP",
                "params": {"nprobe": 10}
            }

            results = self.collection.search(
                data=[query_embedding[0].tolist()],
                anns_field="embedding",
                param=search_params,
                limit=1,
                expr=f'task_type == "{task_type}"',
                output_fields=["results"]
            )

            if results and len(results[0]) > 0:
                hit = results[0][0]
                similarity = hit.score

                if similarity >= threshold:
                    cached_results = json.loads(hit.entity.get("results"))
                    logger.info(f"Cache hit with similarity: {similarity:.4f}")
                    return cached_results, similarity

            return None, 0.0
        except Exception as e:
            logger.error(f"Failed to search cache: {e}")
            return None, 0.0

    def delete_from_cache(self, cache_id: str):
        try:
            self.collection.delete(f'id == "{cache_id}"')
            self.collection.flush()
            logger.info(f"Deleted from cache: {cache_id}")
        except Exception as e:
            logger.error(f"Failed to delete from cache: {e}")

    def clear_cache(self):
        try:
            collection_name = settings.MILVUS_COLLECTION_NAME
            if utility.has_collection(collection_name):
                utility.drop_collection(collection_name)
                self._create_collection()
            logger.info("Cache cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear cache: {e}")

    def get_cache_stats(self) -> dict:
        try:
            return {
                "total_entries": self.collection.num_entities,
                "collection_name": settings.MILVUS_COLLECTION_NAME
            }
        except Exception as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {"total_entries": 0, "collection_name": settings.MILVUS_COLLECTION_NAME}


vector_store = VectorStore()
