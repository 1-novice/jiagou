import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from config.settings import settings
    print("✓ Settings loaded successfully")
    
    from semantic_cache.vector_store import VectorStore
    print("✓ VectorStore module imported successfully")
    
    print("\nConfiguration settings:")
    print(f"  Embedding model path: {settings.EMBEDDING_MODEL_PATH}")
    print(f"  Milvus host: {settings.MILVUS_HOST}")
    print(f"  Milvus port: {settings.MILVUS_PORT}")
    print(f"  Milvus collection: {settings.MILVUS_COLLECTION_NAME}")
    print(f"  Milvus dimension: {settings.MILVUS_DIM}")
    
    print("\n✓ All imports successful! Code syntax is correct.")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
