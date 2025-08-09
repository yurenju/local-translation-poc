# 即時語音翻譯工具

即時監聽麥克風和系統音訊，自動識別英文/日文語音並翻譯成中文。

## 系統需求

- Windows 10/11
- Python 3.10+
- NVIDIA GPU (建議 RTX 3060 以上)
- CUDA Toolkit (會自動安裝對應版本)

## 安裝步驟

### 1. 建立虛擬環境

```bash
python -m venv venv
```

### 2. 啟動虛擬環境

```bash
# Windows
venv\Scripts\activate

# 如果使用 PowerShell
venv\Scripts\Activate.ps1
```

### 3. 安裝依賴套件

#### 一般 GPU (RTX 4090 及以下)

```bash
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

#### RTX 5090 使用者

```bash
pip install --upgrade pip
# RTX 5090 需要 PyTorch nightly 版本
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r requirements.txt
```

## 使用方法

### 快速開始

```bash
# 執行翻譯器
python translator.py
```

### 測試工具

```bash
# 測試系統和 GPU
python test_models.py

# 測試音訊裝置
python test_audio.py

# 檢查 GPU 設定
python gpu_selector.py
```

## 程式說明

| 檔案              | 說明                               |
| ----------------- | ---------------------------------- |
| `translator.py`   | 即時語音翻譯器（Whisper + M2M100） |
| `test_models.py`  | 測試 GPU 和模型載入                |
| `test_audio.py`   | 測試音訊裝置                       |
| `gpu_selector.py` | GPU 選擇工具（多 GPU 系統）        |

## 運作原理

1. **音訊捕捉**：同時監聽麥克風和系統音訊（WASAPI loopback）
2. **語音識別**：使用 OpenAI Whisper 將音訊轉成文字
3. **語言偵測**：自動識別英文或日文
4. **即時翻譯**：使用 Transformers 模型翻譯成中文
5. **串流輸出**：即時顯示原文和翻譯結果

## 故障排除

### 問題：CUDA 不可用

```bash
# 檢查 CUDA 是否正確安裝
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

### 問題：RTX 5090 顯示不相容

```bash
# 解除安裝舊版 PyTorch
pip uninstall torch torchvision torchaudio -y

# 安裝 nightly 版本
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```

### 問題：找不到音訊裝置

- 確認麥克風權限已開啟
- Windows 設定 → 隱私權 → 麥克風
- 某些應用程式（如 Netflix）的音訊可能因 DRM 保護無法捕捉

### 問題：記憶體不足

- 關閉其他佔用 GPU 記憶體的程式
- 考慮使用較小的 Whisper 模型（在 translator.py 中修改）

## 模型快取位置

模型會自動下載並快取在：

- Whisper: `~/.cache/whisper/`
- Transformers: `~/.cache/huggingface/`

首次執行需要下載模型（約 2-5GB），之後可離線使用。

## 移除專案

1. 刪除專案資料夾
2. 清理模型快取（選擇性）：

```powershell
# Windows
rmdir /s %USERPROFILE%\.cache\whisper
rmdir /s %USERPROFILE%\.cache\huggingface
```

## 授權

本專案採用 MIT 授權條款，詳見 [LICENSE](LICENSE) 檔案。

### 使用的開源專案
- OpenAI Whisper - MIT License
- Hugging Face Transformers - Apache 2.0
- PyTorch - BSD-3-Clause
- 其他依賴套件請參考 requirements.txt
