#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GPU 選擇工具 - 確保使用 NVIDIA GPU
"""

import torch
import os

def select_nvidia_gpu():
    """
    選擇 NVIDIA GPU，避免使用 Intel GPU
    """
    if not torch.cuda.is_available():
        print("CUDA 不可用，將使用 CPU")
        return "cpu"
    
    # 列出所有 GPU
    gpu_count = torch.cuda.device_count()
    print(f"找到 {gpu_count} 個 GPU:")
    
    nvidia_gpu = None
    for i in range(gpu_count):
        device_name = torch.cuda.get_device_name(i)
        print(f"  GPU {i}: {device_name}")
        
        # 優先選擇 NVIDIA GPU
        if "NVIDIA" in device_name.upper() and nvidia_gpu is None:
            nvidia_gpu = i
    
    if nvidia_gpu is not None:
        device = f"cuda:{nvidia_gpu}"
        print(f"選擇 NVIDIA GPU: {torch.cuda.get_device_name(nvidia_gpu)}")
        # 設定環境變數，確保只使用 NVIDIA GPU
        os.environ['CUDA_VISIBLE_DEVICES'] = str(nvidia_gpu)
        torch.cuda.set_device(nvidia_gpu)
        return device
    else:
        # 沒有找到 NVIDIA GPU，使用第一個可用的 GPU
        device = "cuda:0"
        print(f"未找到 NVIDIA GPU，使用: {torch.cuda.get_device_name(0)}")
        return device

def get_best_device():
    """
    獲取最佳可用裝置（優先 NVIDIA GPU）
    """
    # 強制使用 NVIDIA GPU
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    
    # 檢查是否有 CUDA
    if torch.cuda.is_available():
        # 如果有多個 GPU，選擇 NVIDIA
        if torch.cuda.device_count() > 1:
            return select_nvidia_gpu()
        else:
            # 只有一個 GPU
            device_name = torch.cuda.get_device_name(0)
            print(f"使用 GPU: {device_name}")
            if "Intel" in device_name:
                print("警告：偵測到 Intel GPU，效能可能較差")
                print("建議檢查 NVIDIA 驅動程式是否正確安裝")
            return "cuda:0"
    else:
        print("CUDA 不可用，使用 CPU")
        return "cpu"

if __name__ == "__main__":
    print("=" * 60)
    print("GPU 選擇測試")
    print("=" * 60)
    
    device = get_best_device()
    print(f"\n最終選擇: {device}")
    
    if device.startswith("cuda"):
        # 測試 GPU
        print("\n測試 GPU 運算...")
        x = torch.randn(1000, 1000).to(device)
        y = torch.randn(1000, 1000).to(device)
        z = torch.matmul(x, y)
        print("GPU 運算測試成功！")
        
        # 顯示記憶體使用
        print(f"\nGPU 記憶體:")
        print(f"  已分配: {torch.cuda.memory_allocated(device) / 1e9:.2f} GB")
        print(f"  已保留: {torch.cuda.memory_reserved(device) / 1e9:.2f} GB")