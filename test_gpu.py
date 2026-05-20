import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 60)
print("GPU 环境测试")
print("=" * 60)

try:
    import torch
    print("\n✅ PyTorch 导入成功")
    
    print(f"\nPyTorch 版本: {torch.__version__}")
    
    if torch.cuda.is_available():
        print("✅ CUDA 可用")
        print(f"   - GPU 数量: {torch.cuda.device_count()}")
        print(f"   - 当前 GPU: {torch.cuda.current_device()}")
        print(f"   - GPU 名称: {torch.cuda.get_device_name(0)}")
        print(f"   - CUDA 版本: {torch.version.cuda}")
        
        # 测试 GPU 计算
        print("\n测试 GPU 计算...")
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print(f"✅ GPU 矩阵乘法成功! 结果形状: {z.shape}")
        
        # 测试 CUDA 操作
        print("\n测试 CUDA 操作...")
        tensor = torch.tensor([1.0, 2.0, 3.0]).cuda()
        result = tensor * 2
        print(f"✅ CUDA 张量操作成功! 结果: {result.cpu().numpy()}")
        
    else:
        print("❌ CUDA 不可用")
        print("   - 请检查 NVIDIA 驱动和 CUDA 工具包是否安装正确")
        
except ImportError as e:
    print(f"❌ PyTorch 导入失败: {e}")
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
print("测试完成")
print("=" * 60)