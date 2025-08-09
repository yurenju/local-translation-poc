# 即時語音轉文字與翻譯工具 PRD (POC)

## 1. 產品概述

### 1.1 產品名稱
Real-time Audio Stream Translator (POC)

### 1.2 產品目標
開發一個極簡的命令列工具，持續監聽音訊（麥克風+系統聲音），即時串流輸出原文和繁體中文翻譯。

### 1.3 目標用戶
POC 測試人員，驗證即時語音翻譯的可行性

## 2. 核心功能需求

### 2.1 音訊捕捉
- **固定配置**：同時監聽麥克風和系統音訊
- **持續串流**：程式啟動後持續監聽直到手動停止

### 2.2 語音轉文字
- **模型**：OpenAI Whisper medium 或 large（利用 GPU 加速）
- **語言**：自動偵測並同時支援英文和日文（混合輸入）
- **串流處理**：每 1-2 秒處理一次音訊片段（GPU 加速）
- **混合語言支援**：可在同一段對話中切換英文和日文

### 2.3 文字翻譯
- **固定配置**：
  - 英文→繁體中文
  - 日文→繁體中文
  - 自動偵測來源語言並翻譯
- **翻譯模型**：使用較大的本地模型
  - facebook/mbart-large-50-many-to-many-mmt
  - 或 facebook/m2m100_1.2B
- **GPU 加速**：使用 CUDA 加速推理
- **離線運行**：所有翻譯在本機完成，無需網路連接

### 2.4 輸出方式
- **簡單輸出**：直接在終端打印，不做 UI 優化
- **格式**：
  ```
  [原文] Hello, how are you today?
  [翻譯] 你好，你今天好嗎？
  
  [原文] これは例です。
  [翻譯] 這是一個例子。
  ```
- **句子處理**：簡單斷行，不做複雜的句子重組

## 3. 技術規格

### 3.1 開發語言
Python 3.8+

### 3.2 核心依賴
- **音訊處理**：pyaudiowpatch（Windows 系統音訊捕捉）
- **語音識別**：openai-whisper
- **翻譯模型**：transformers + torch (CUDA 11.8+)
- **預訓練模型**：
  - Whisper medium/large: ~1.5GB/3GB
  - facebook/m2m100_1.2B: ~5GB
  - 或 facebook/mbart-large-50: ~2.5GB

### 3.3 系統需求
- **作業系統**：Windows 10/11
- **GPU**：NVIDIA RTX 5090 (24GB VRAM)
- **記憶體**：16GB+ RAM
- **儲存空間**：至少 10GB
  - Whisper large: ~3GB
  - 翻譯模型: ~5GB
  - CUDA/PyTorch: ~2GB
- **軟體需求**：
  - CUDA Toolkit 11.8 或 12.1
  - Python 3.10+
- **網路**：首次執行需要下載模型，之後可離線使用

## 4. POC 範圍限制

### 4.1 極簡設計原則
- 無參數配置（全部寫死）
- 無 UI 優化（純文字輸出）
- 無歷史記錄
- 無錯誤恢復（出錯就停止）
- 不處理句子重組（簡單斷行輸出）

### 4.2 固定配置
- 永遠同時監聽麥克風和系統音訊
- 輸入語言：英文、日文（自動偵測）
- 輸出語言：繁體中文
- 音訊片段：每 1-2 秒處理一次（GPU 加速）

## 5. 使用流程

### 5.1 啟動流程
```bash
# 無參數，直接執行
$ python translator.py
```

### 5.2 運行時操作
- 程式啟動後自動開始監聽
- 持續輸出偵測到的語音和翻譯
- `Ctrl+C`：停止程式

## 6. 成功指標

### 6.1 功能指標
- 能夠成功捕捉音訊
- 能夠識別英文和日文語音
- 能夠翻譯成繁體中文
- 延遲時間不超過 2 秒（GPU 加速）
- GPU 記憶體使用量 < 12GB

### 6.2 POC 驗證點
- 技術可行性驗證
- 基本使用案例實現
- 效能基準建立

## 7. 開發階段

### Phase 1: 基礎設置（半天）
- 安裝 Python 套件
- 下載 Whisper small 模型
- 測試音訊捕捉

### Phase 2: 核心功能（1 天）
- 實作音訊串流監聽
- 整合 Whisper
- 整合翻譯 API

### Phase 3: 測試（半天）
- 測試英文輸入
- 測試日文輸入
- 確認即時性

## 8. 風險與限制

### 8.1 技術風險
- 系統音訊捕捉在不同 OS 的相容性
- 模型載入時間可能較長
- 即時處理可能消耗大量 CPU/GPU 資源

### 8.2 限制
- POC 階段不處理複雜的音訊場景（如多人對話）
- 首次執行需要下載模型檔案（之後可完全離線）
- 翻譯品質依賴於選用的本地模型

## 9. 實作範例

### 9.1 預期輸出範例
```
程式啟動中...
載入 Whisper 模型...
開始監聽音訊...
--------------------
[原文] Hello everyone, welcome to today's presentation.
[翻譯] 大家好，歡迎來到今天的簡報。

[原文] We will discuss the new features.
[翻譯] 我們將討論新功能。

[原文] こんにちは、今日は新しいプロジェクトについて話します。
[翻譯] 你好，今天要談談新的專案。

[原文] Let me show you the demo.
[翻譯] 讓我展示示範給你看。

[原文] ありがとうございます。
[翻譯] 謝謝您。

[原文] Now switching back to English for the technical details.
[翻譯] 現在切換回英文來說明技術細節。
...
```

### 9.2 最小可行程式碼結構
```python
# translator.py
import torch
import whisper
import pyaudiowpatch as pyaudio
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer

# 確認 CUDA 可用
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用裝置: {device}")

# 載入模型（使用 GPU）
whisper_model = whisper.load_model("large", device=device)
tokenizer = M2M100Tokenizer.from_pretrained("facebook/m2m100_1.2B")
translation_model = M2M100ForConditionalGeneration.from_pretrained("facebook/m2m100_1.2B").to(device)

# 設定翻譯語言
tokenizer.src_lang = "en"  # 預設英文
tokenizer.tgt_lang = "zh"   # 目標中文

# 開始監聽迴圈
while True:
    audio = capture_audio()  # 1-2秒音訊
    result = whisper_model.transcribe(audio, fp16=True)  # 使用 FP16 加速
    text = result['text']
    language = result['language']
    
    if text:
        print(f"[原文] {text}")
        
        # 設定來源語言
        if language == 'ja':
            tokenizer.src_lang = "ja"
        else:
            tokenizer.src_lang = "en"
            
        # 翻譯
        encoded = tokenizer(text, return_tensors="pt").to(device)
        generated_tokens = translation_model.generate(**encoded, forced_bos_token_id=tokenizer.get_lang_id("zh"))
        translated = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
        
        print(f"[翻譯] {translated}")
        print()
```