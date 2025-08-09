#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
測試 M2M100 模型支援的語言代碼
"""

from transformers import M2M100Tokenizer

print("檢查 M2M100 模型支援的語言...")
print("=" * 60)

# 載入 tokenizer
tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_418M")

# 獲取所有支援的語言
languages = tokenizer.lang_code_to_id.keys()

# 尋找中文相關的語言代碼
chinese_langs = [lang for lang in languages if 'zh' in lang.lower()]

print(f"找到 {len(languages)} 種支援的語言")
print(f"\n中文相關的語言代碼：")
for lang in chinese_langs:
    lang_id = tokenizer.get_lang_id(lang)
    print(f"  {lang}: ID={lang_id}")

# 測試不同的中文設定
print("\n測試翻譯目標語言設定：")
test_langs = ["zh", "zh_CN", "zh_TW", "yue", "wuu"]
for lang in test_langs:
    try:
        lang_id = tokenizer.get_lang_id(lang)
        print(f"  ✓ {lang}: 支援 (ID={lang_id})")
    except:
        print(f"  ✗ {lang}: 不支援")

print("\n" + "=" * 60)
print("提示：")
print("  zh    - 中文（預設簡體）")
print("  zh_CN - 簡體中文（如果支援）")  
print("  zh_TW - 繁體中文（如果支援）")
print("  yue   - 粵語")
print("  wuu   - 吳語")