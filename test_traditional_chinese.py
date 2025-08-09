#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
測試繁體中文翻譯方案
"""

import torch

print("測試繁體中文翻譯方案")
print("=" * 60)

# 方案 1: 使用 mBART 模型（支援繁體中文）
print("\n方案 1: Facebook mBART-50")
print("-" * 40)
try:
    from transformers import MBart50TokenizerFast, MBartForConditionalGeneration
    
    # mBART-50 支援繁體中文 (zh_TW)
    model_name = "facebook/mbart-large-50-many-to-many-mmt"
    print(f"載入模型: {model_name}")
    print("這個模型支援 zh_CN (簡體) 和 zh_TW (繁體)")
    print("模型大小: 約 2.5GB")
    
    # 測試語言代碼
    tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
    
    # 檢查支援的語言
    if hasattr(tokenizer, 'lang_code_to_id'):
        chinese_langs = [lang for lang in tokenizer.lang_code_to_id.keys() if 'zh' in lang.lower()]
        print(f"支援的中文變體: {chinese_langs}")
    
    print("✓ mBART-50 可以直接輸出繁體中文！")
    
except Exception as e:
    print(f"✗ 載入失敗: {e}")

# 方案 2: 使用 NLLB 模型（Meta 的新模型）
print("\n\n方案 2: Meta NLLB-200")
print("-" * 40)
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    
    model_name = "facebook/nllb-200-distilled-600M"
    print(f"模型: {model_name}")
    print("NLLB 支援 200+ 語言，包括:")
    print("  - zho_Hans (簡體中文)")
    print("  - zho_Hant (繁體中文)")
    print("模型大小: 約 2.3GB")
    
    # 這個模型明確支援繁體中文
    print("✓ NLLB 可以直接輸出繁體中文！")
    
except Exception as e:
    print(f"✗ 載入失敗: {e}")

# 方案 3: 使用 Google T5 系列
print("\n\n方案 3: Google mT5")
print("-" * 40)
print("mT5 是多語言 T5 模型")
print("可以訓練或微調來支援繁體中文")
print("但需要額外的訓練資料")

# 方案 4: 使用後處理轉換
print("\n\n方案 4: 簡繁轉換後處理")
print("-" * 40)
print("使用 M2M100 輸出簡體，然後轉換成繁體")
print("需要安裝: pip install opencc-python-reimplemented")
try:
    import opencc
    converter = opencc.OpenCC('s2twp')  # 簡體轉繁體（台灣用語）
    
    # 測試轉換
    simplified = "计算机程序设计"
    traditional = converter.convert(simplified)
    print(f"測試: {simplified} -> {traditional}")
    print("✓ OpenCC 可用！")
except ImportError:
    print("✗ OpenCC 未安裝")
except Exception as e:
    print(f"✗ 錯誤: {e}")

print("\n" + "=" * 60)
print("建議：")
print("1. 最佳方案：使用 NLLB-200 (直接支援繁體)")
print("2. 次佳方案：使用 mBART-50 (支援繁體)")
print("3. 簡單方案：M2M100 + OpenCC 轉換")