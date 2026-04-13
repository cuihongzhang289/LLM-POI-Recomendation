#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LightGCN-PyTorch 环境检测脚本
用于验证 AutoDL 服务器环境配置是否正确
"""

import sys
import subprocess

def print_header(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def check_package(package_name, import_name=None):
    """检查包是否安装"""
    if import_name is None:
        import_name = package_name
    
    try:
        module = __import__(import_name)
        version = getattr(module, '__version__', 'unknown')
        print(f"  ✓ {package_name}: {version}")
        return True
    except ImportError as e:
        print(f"  ✗ {package_name}: 未安装 ({e})")
        return False

def check_torch():
    """检查 PyTorch 环境"""
    print_header("PyTorch 环境检查")
    
    try:
        import torch
        print(f"  ✓ PyTorch: {torch.__version__}")
        print(f"  ✓ CUDA 可用：{torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"  ✓ CUDA 版本：{torch.version.cuda}")
            print(f"  ✓ GPU 数量：{torch.cuda.device_count()}")
            print(f"  ✓ 当前 GPU: {torch.cuda.current_device()}")
            print(f"  ✓ GPU 名称：{torch.cuda.get_device_name(0)}")
        else:
            print("  ⚠ 警告：CUDA 不可用，将使用 CPU 运行")
        
        # 检查稀疏张量 API
        if hasattr(torch, 'sparse_coo_tensor'):
            print(f"  ✓ sparse_coo_tensor: 可用")
        else:
            print(f"  ✗ sparse_coo_tensor: 不可用")
            
        return True
    except Exception as e:
        print(f"  ✗ PyTorch 检查失败：{e}")
        return False

def check_cuda():
    """检查 CUDA 环境"""
    print_header("CUDA 环境检查")
    
    try:
        import torch
        if not torch.cuda.is_available():
            print("  ✗ CUDA 不可用")
            return False
        
        # 运行一个简单的 CUDA 测试
        x = torch.rand(5, 3).cuda()
        y = torch.rand(3, 5).cuda()
        z = torch.mm(x, y)
        print(f"  ✓ CUDA 矩阵乘法测试：通过")
        return True
    except Exception as e:
        print(f"  ✗ CUDA 测试失败：{e}")
        return False

def check_optional_packages():
    """检查可选包"""
    print_header("可选包检查")
    
    packages = [
        ('tensorboard', 'tensorboard'),
        ('tqdm', 'tqdm'),
        ('cppimport', 'cppimport'),
    ]
    
    for pkg, import_name in packages:
        check_package(pkg, import_name)

def main():
    print_header("LightGCN-PyTorch 环境检测")
    print(f"Python: {sys.version}")
    print(f"Python 路径：{sys.executable}")
    
    # 核心包检查
    print_header("核心依赖检查")
    core_packages = [
        ('torch', 'torch'),
        ('numpy', 'numpy'),
        ('pandas', 'pandas'),
        ('scipy', 'scipy'),
        ('scikit-learn', 'sklearn'),
    ]
    
    all_ok = True
    for pkg, import_name in core_packages:
        if not check_package(pkg, import_name):
            all_ok = False
    
    # PyTorch 和 CUDA 检查
    check_torch()
    check_cuda()
    
    # 可选包检查
    check_optional_packages()
    
    # 总结
    print_header("检测总结")
    if all_ok:
        print("  ✓ 所有核心依赖已安装")
        print("\n  运行训练命令示例:")
        print("  python main.py --dataset gowalla --epochs 100 --model lgn")
    else:
        print("  ✗ 部分依赖缺失，请先安装缺失的包:")
        print("  pip install -r requirements.txt")
    
    print()

if __name__ == '__main__':
    main()
