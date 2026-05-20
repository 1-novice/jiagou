import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import settings


def test_local_model():
    print("=" * 60)
    print("测试 sentence-transformers 连接本地模型")
    print("=" * 60)
    
    model_path = settings.EMBEDDING_MODEL_PATH
    print(f"\n本地模型路径: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"❌ 错误: 模型路径不存在 - {model_path}")
        return False
    
    print("✅ 模型路径存在")
    
    try:
        from sentence_transformers import SentenceTransformer
        
        print("\n正在加载模型...")
        start_time = time.time()
        
        model = SentenceTransformer(model_path)
        
        load_time = time.time() - start_time
        print(f"✅ 模型加载成功！耗时: {load_time:.2f} 秒")
        
        print(f"\n模型信息:")
        print(f"  - 模型名称: {model._first_module().auto_model.config.name_or_path}")
        print(f"  - 向量维度: {model.get_sentence_embedding_dimension()}")
        
        print("\n测试文本向量化...")
        test_texts = ["你好，世界！", "这是一个测试", "Sentence Transformers 测试"]
        
        start_time = time.time()
        embeddings = model.encode(test_texts, convert_to_numpy=True)
        encode_time = time.time() - start_time
        
        print(f"✅ 向量化成功！耗时: {encode_time:.2f} 秒")
        print(f"  - 输入文本数: {len(test_texts)}")
        print(f"  - 向量形状: {embeddings.shape}")
        print(f"  - 第一个向量前5个值: {embeddings[0][:5]}")
        
        print("\n测试语义相似度...")
        from sklearn.metrics.pairwise import cosine_similarity
        
        sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        print(f"✅ 相似度计算成功！")
        print(f"  - \"你好，世界！\" 和 \"这是一个测试\" 的相似度: {sim:.4f}")
        
        return True
        
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        return False
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_huggingface_connection():
    print("\n" + "=" * 60)
    print("测试 HuggingFace 在线连接（可选）")
    print("=" * 60)
    
    print("\n⚠️  注意：此测试将尝试从 HuggingFace 下载模型")
    print("如果网络受限，此测试可能会失败")
    print("按 Enter 继续测试，或按 Ctrl+C 跳过...")
    
    try:
        input()
    except KeyboardInterrupt:
        print("已跳过在线测试")
        return
    
    try:
        from sentence_transformers import SentenceTransformer
        
        print("\n正在尝试连接 HuggingFace Hub...")
        start_time = time.time()
        
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        load_time = time.time() - start_time
        print(f"✅ HuggingFace 连接成功！耗时: {load_time:.2f} 秒")
        
    except Exception as e:
        print(f"❌ HuggingFace 连接失败（可能是网络限制）: {e}")


if __name__ == "__main__":
    success = test_local_model()
    
    if success:
        print("\n🎉 所有测试通过！sentence-transformers 可以正常工作")
    else:
        print("\n❌ 测试失败，请检查模型路径和环境配置")
    
    test_huggingface_connection()
