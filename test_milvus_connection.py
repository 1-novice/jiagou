import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import settings


def test_milvus_connection():
    print("=" * 70)
    print("测试 Milvus 数据库连接")
    print("=" * 70)
    
    print(f"\n连接配置:")
    print(f"  - Milvus Host: {settings.MILVUS_HOST}")
    print(f"  - Milvus Port: {settings.MILVUS_PORT}")
    print(f"  - Collection Name: {settings.MILVUS_COLLECTION_NAME}")
    print(f"  - Vector Dimension: {settings.MILVUS_DIM}")
    
    try:
        from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
        print("\n✅ pymilvus 模块导入成功")
        
    except ImportError as e:
        print(f"❌ pymilvus 模块导入失败: {e}")
        return False
    
    try:
        print("\n正在连接 Milvus...")
        start_time = time.time()
        
        connections.connect(
            host=settings.MILVUS_HOST,
            port=settings.MILVUS_PORT
        )
        
        connect_time = time.time() - start_time
        print(f"✅ Milvus 连接成功！耗时: {connect_time:.2f} 秒")
        
        print("\n检查服务器状态...")
        if connections.has_connection("default"):
            print("✅ 连接已建立")
        else:
            print("❌ 连接未建立")
            return False
        
        print("\n列出所有集合...")
        collections = utility.list_collections()
        print(f"✅ 当前集合列表: {collections}")
        
        test_collection_name = "test_inference_cache"
        
        print(f"\n创建测试集合: {test_collection_name}")
        
        if utility.has_collection(test_collection_name):
            utility.drop_collection(test_collection_name)
            print(f"已删除已存在的测试集合")
        
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=200),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=settings.MILVUS_DIM),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=10000),
            FieldSchema(name="results", dtype=DataType.VARCHAR, max_length=10000),
            FieldSchema(name="task_type", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="texts_json", dtype=DataType.VARCHAR, max_length=10000)
        ]
        
        schema = CollectionSchema(fields, description="Test inference cache collection")
        collection = Collection(name=test_collection_name, schema=schema)
        
        print("✅ 集合创建成功")
        
        print("\n创建索引...")
        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "IP",
            "params": {"nlist": 128}
        }
        collection.create_index(field_name="embedding", index_params=index_params)
        print("✅ 索引创建成功")
        
        print("\n加载集合...")
        collection.load()
        print("✅ 集合加载成功")
        
        print("\n测试数据插入...")
        import numpy as np
        
        test_embeddings = np.random.rand(3, settings.MILVUS_DIM).tolist()
        test_ids = ["test_id_1", "test_id_2", "test_id_3"]
        test_texts = ["测试文本1", "测试文本2", "测试文本3"]
        
        data = [
            test_ids,
            test_embeddings,
            test_texts,
            ['["result1"]', '["result2"]', '["result3"]'],
            ["general", "general", "code_explanation"],
            ['["text1"]', '["text2"]', '["text3"]']
        ]
        
        mr = collection.insert(data)
        collection.flush()
        
        print(f"✅ 数据插入成功！插入行数: {mr.insert_count}")
        print(f"   集合总实体数: {collection.num_entities}")
        
        print("\n测试向量搜索...")
        query_embedding = np.random.rand(1, settings.MILVUS_DIM).tolist()
        
        search_params = {
            "metric_type": "IP",
            "params": {"nprobe": 10}
        }
        
        results = collection.search(
            data=query_embedding,
            anns_field="embedding",
            param=search_params,
            limit=2,
            output_fields=["text", "task_type"]
        )
        
        if len(results[0]) > 0:
            print("✅ 向量搜索成功！")
            for hit in results[0]:
                print(f"   - ID: {hit.id}, 相似度: {hit.score:.4f}, 文本: {hit.entity.get('text')}")
        else:
            print("❌ 搜索无结果")
        
        print("\n测试数据删除...")
        collection.delete(f'task_type == "code_explanation"')
        collection.flush()
        print(f"✅ 数据删除成功！剩余实体数: {collection.num_entities}")
        
        print("\n清理测试集合...")
        utility.drop_collection(test_collection_name)
        print("✅ 测试集合已删除")
        
        print("\n断开连接...")
        connections.disconnect("default")
        print("✅ 连接已断开")
        
        return True
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_actual_vector_store():
    print("\n" + "=" * 70)
    print("测试实际的 VectorStore 模块")
    print("=" * 70)
    
    try:
        from semantic_cache.vector_store import VectorStore
        
        print("\n创建 VectorStore 实例...")
        vector_store = VectorStore()
        print("✅ VectorStore 创建成功")
        
        print(f"\n集合信息:")
        print(f"   - 集合名称: {settings.MILVUS_COLLECTION_NAME}")
        print(f"   - 实体数量: {vector_store.collection.num_entities}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ VectorStore 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("Milvus 数据库连接测试")
    print("=" * 70)
    print("注意：请确保 Milvus 服务已启动并运行")
    print("=" * 70 + "\n")
    
    milvus_ok = test_milvus_connection()
    
    if milvus_ok:
        print("\n🎉 Milvus 基础连接测试通过！")
        test_actual_vector_store()
    else:
        print("\n❌ Milvus 连接测试失败，请检查:")
        print("   1. Milvus 服务是否已启动")
        print("   2. 网络连接是否正常")
        print("   3. 主机和端口配置是否正确")
