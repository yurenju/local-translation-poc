#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
測試模型載入和 GPU
"""

import torch
import sys
import os

# Set encoding for Windows
if sys.platform == 'win32':
    import locale
    locale.setlocale(locale.LC_ALL, '')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

def test_cuda():
    """Test CUDA availability"""
    print("=" * 60)
    print("CUDA 測試")
    print("=" * 60)
    
    # Force NVIDIA GPU
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first NVIDIA GPU
    
    if torch.cuda.is_available():
        print("[OK] CUDA 可用")
        print(f"  裝置名稱: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA 版本: {torch.version.cuda}")
        print(f"  PyTorch 版本: {torch.__version__}")
        
        # Test CUDA memory
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  總記憶體: {total_memory:.1f} GB")
        
        # Simple CUDA test
        x = torch.randn(1000, 1000).cuda()
        y = torch.randn(1000, 1000).cuda()
        z = torch.matmul(x, y)
        print(f"  矩陣運算測試: OK")
        
        return True
    else:
        print("[FAIL] CUDA 不可用")
        print("  將使用 CPU (速度會較慢)")
        return False
    
def test_whisper():
    """Test Whisper model loading"""
    print("\n" + "=" * 60)
    print("Whisper 模型測試")
    print("=" * 60)
    
    try:
        import whisper
        print("[OK] Whisper 套件已安裝")
        
        print("載入 Whisper base 模型...")
        # Force NVIDIA GPU
        if torch.cuda.is_available():
            # List all available GPUs
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            # Use NVIDIA GPU (usually index 0)
            device = "cuda:0"
        else:
            device = "cpu"
        print(f"  選擇裝置: {device}")
        model = whisper.load_model("base", device=device)
        print("[OK] Whisper base 模型載入成功")
        
        # Test with dummy audio
        import numpy as np
        dummy_audio = np.zeros(16000, dtype=np.float32)  # 1 second of silence
        result = model.transcribe(dummy_audio)
        print("[OK] Whisper 推理測試成功")
        
        return True
    except Exception as e:
        print(f"[FAIL] Whisper 錯誤: {e}")
        return False

def test_translation():
    """Test translation models"""
    print("\n" + "=" * 60)
    print("翻譯模型測試")
    print("=" * 60)
    
    try:
        from transformers import pipeline
        print("[OK] Transformers 套件已安裝")
        
        # Test English to Chinese
        print("測試英文→中文翻譯...")
        en_translator = pipeline(
            "translation",
            model="Helsinki-NLP/opus-mt-en-zh",
            device=0 if torch.cuda.is_available() else -1
        )
        
        test_text = "Hello, this is a test."
        result = en_translator(test_text)
        print(f"  原文: {test_text}")
        print(f"  翻譯: {result[0]['translation_text']}")
        print("[OK] 英文翻譯模型成功")
        
        return True
    except Exception as e:
        print(f"[FAIL] 翻譯模型錯誤: {e}")
        print(f"  請執行: pip install transformers sacremoses")
        return False

def test_audio():
    """Test audio library"""
    print("\n" + "=" * 60)
    print("音訊套件測試")
    print("=" * 60)
    
    try:
        import pyaudiowpatch as pyaudio
        print("[OK] PyAudioWPatch 已安裝")
        
        p = pyaudio.PyAudio()
        device_count = p.get_device_count()
        print(f"  找到 {device_count} 個音訊裝置")
        
        # Find loopback device
        loopback_found = False
        for i in range(device_count):
            info = p.get_device_info_by_index(i)
            if 'loopback' in info['name'].lower():
                loopback_found = True
                break
        
        if loopback_found:
            print("[OK] 找到 WASAPI Loopback 裝置 (系統音訊)")
        else:
            print("[WARNING] 未找到 Loopback 裝置 (可能無法捕捉系統音訊)")
        
        p.terminate()
        return True
    except ImportError:
        print("[FAIL] PyAudioWPatch 未安裝")
        print("  請執行: pip install PyAudioWPatch")
        return False
    except Exception as e:
        print(f"[FAIL] 音訊套件錯誤: {e}")
        return False

def main():
    print("即時語音翻譯工具 - 系統測試")
    print("=" * 60)
    
    tests = [
        ("CUDA", test_cuda),
        ("Whisper", test_whisper),
        ("Translation", test_translation),
        ("Audio", test_audio)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            results.append((name, test_func()))
        except Exception as e:
            print(f"\n測試 {name} 時發生錯誤: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("測試結果總結")
    print("=" * 60)
    
    all_passed = True
    for name, passed in results:
        status = "[OK]" if passed else "[FAIL]"
        print(f"{status} {name}")
        if not passed:
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("所有測試通過! 可以執行 translator.py")
    else:
        print("部分測試失敗，請檢查上方錯誤訊息")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())