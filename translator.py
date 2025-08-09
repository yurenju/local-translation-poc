#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys
import time
import queue
import threading
import numpy as np
import torch
import whisper
import pyaudiowpatch as pyaudio
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from colorama import init, Fore, Style
import os
import warnings

# 抑制警告
warnings.filterwarnings("ignore")

# Force NVIDIA GPU
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Initialize colorama for Windows
init()

class RealTimeTranslator:
    def select_nvidia_gpu(self):
        """選擇 NVIDIA GPU"""
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"{Fore.YELLOW}偵測到 {gpu_count} 個 GPU:{Style.RESET_ALL}")
            for i in range(gpu_count):
                device_name = torch.cuda.get_device_name(i)
                print(f"  GPU {i}: {device_name}")
                if "NVIDIA" in device_name.upper():
                    torch.cuda.set_device(i)
                    return f"cuda:{i}"
            return "cuda:0"
        return "cpu"
    
    def __init__(self):
        self.device = self.select_nvidia_gpu()
        print(f"{Fore.CYAN}使用裝置: {self.device}{Style.RESET_ALL}")
        
        # Audio parameters
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 2
        self.RATE = 16000
        self.RECORD_SECONDS = 2  # Process every 2 seconds
        
        # Audio queue
        self.audio_queue = queue.Queue()
        self.running = False
        
        # Initialize PyAudio
        self.audio = pyaudio.PyAudio()
        
        print(f"{Fore.YELLOW}載入 Whisper 模型...{Style.RESET_ALL}")
        self.whisper_model = whisper.load_model("base", device=self.device)  # 使用 base 加快載入
        
        print(f"{Fore.YELLOW}載入 NLLB 翻譯模型（支援繁體中文）...{Style.RESET_ALL}")
        # 使用 NLLB-200 distilled 版本（較小但仍然準確）
        model_name = "facebook/nllb-200-distilled-600M"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.translation_model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        
        # NLLB 語言代碼
        # 來源語言：eng_Latn (英文), jpn_Jpan (日文)
        # 目標語言：zho_Hant (繁體中文)
        self.target_lang = "zho_Hant"
        
        print(f"{Fore.GREEN}模型載入完成！目標語言：繁體中文{Style.RESET_ALL}")
        
    def get_audio_devices(self):
        """Get available audio devices"""
        info = self.audio.get_host_api_info_by_index(0)
        numdevices = info.get('deviceCount')
        
        mic_device = None
        loopback_device = None
        
        for i in range(0, numdevices):
            device_info = self.audio.get_device_info_by_host_api_device_index(0, i)
            if device_info.get('maxInputChannels') > 0:
                device_name = device_info.get('name')
                print(f"Input Device {i}: {device_name}")
                
                # Find microphone
                if mic_device is None and "microphone" in device_name.lower():
                    mic_device = i
                    
                # Find WASAPI loopback device for system audio
                if "wasapi" in device_name.lower() and "loopback" in device_name.lower():
                    loopback_device = i
                    
        return mic_device, loopback_device
    
    def capture_audio(self):
        """Capture audio from both microphone and system audio"""
        mic_device, loopback_device = self.get_audio_devices()
        
        # Open microphone stream
        mic_stream = None
        if mic_device is not None:
            try:
                mic_stream = self.audio.open(
                    format=self.FORMAT,
                    channels=1,
                    rate=self.RATE,
                    input=True,
                    input_device_index=mic_device,
                    frames_per_buffer=self.CHUNK
                )
                print(f"{Fore.GREEN}麥克風已連接{Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.RED}麥克風連接失敗: {e}{Style.RESET_ALL}")
        
        # Open system audio stream (WASAPI loopback)
        system_stream = None
        if loopback_device is not None:
            try:
                # Get the device info for loopback
                loopback_info = self.audio.get_device_info_by_index(loopback_device)
                system_stream = self.audio.open(
                    format=self.FORMAT,
                    channels=loopback_info['maxInputChannels'],
                    rate=int(loopback_info['defaultSampleRate']),
                    input=True,
                    input_device_index=loopback_device,
                    frames_per_buffer=self.CHUNK
                )
                print(f"{Fore.GREEN}系統音訊已連接{Style.RESET_ALL}")
            except Exception as e:
                print(f"{Fore.RED}系統音訊連接失敗: {e}{Style.RESET_ALL}")
        
        print(f"{Fore.GREEN}開始監聽音訊...{Style.RESET_ALL}")
        print("-" * 50)
        
        while self.running:
            audio_data = []
            
            # Collect audio for RECORD_SECONDS
            for _ in range(0, int(self.RATE / self.CHUNK * self.RECORD_SECONDS)):
                combined_audio = np.zeros(self.CHUNK, dtype=np.int16)
                
                # Read from microphone
                if mic_stream and mic_stream.is_active():
                    try:
                        mic_data = mic_stream.read(self.CHUNK, exception_on_overflow=False)
                        mic_array = np.frombuffer(mic_data, dtype=np.int16)
                        combined_audio += mic_array[:self.CHUNK]
                    except:
                        pass
                
                # Read from system audio
                if system_stream and system_stream.is_active():
                    try:
                        system_data = system_stream.read(self.CHUNK, exception_on_overflow=False)
                        system_array = np.frombuffer(system_data, dtype=np.int16)
                        # Handle multi-channel audio by averaging
                        if len(system_array) > self.CHUNK:
                            system_array = system_array.reshape(-1, 2).mean(axis=1).astype(np.int16)
                        combined_audio += system_array[:self.CHUNK]
                    except:
                        pass
                
                audio_data.append(combined_audio)
            
            # Convert to float32 for Whisper
            audio_array = np.concatenate(audio_data).astype(np.float32) / 32768.0
            
            # Add to queue for processing
            if np.abs(audio_array).mean() > 0.001:  # Only process if there's sound
                self.audio_queue.put(audio_array)
        
        # Clean up
        if mic_stream:
            mic_stream.stop_stream()
            mic_stream.close()
        if system_stream:
            system_stream.stop_stream()
            system_stream.close()
    
    def process_audio(self):
        """Process audio from queue"""
        while self.running:
            try:
                # Get audio from queue
                audio_data = self.audio_queue.get(timeout=1)
                
                # Transcribe with Whisper
                with torch.no_grad():
                    result = self.whisper_model.transcribe(
                        audio_data,
                        language=None,  # Auto-detect language
                        fp16=(self.device == "cuda")
                    )
                
                text = result.get('text', '').strip()
                language = result.get('language', 'unknown')
                
                if text:
                    print(f"{Fore.WHITE}[原文-{language}] {text}{Style.RESET_ALL}")
                    
                    # Translate based on detected language
                    if language in ['en', 'ja']:
                        translated_text = self.translate(text, language)
                        print(f"{Fore.GREEN}[繁體中文] {translated_text}{Style.RESET_ALL}")
                        print()
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"{Fore.RED}處理錯誤: {e}{Style.RESET_ALL}")
    
    def translate(self, text, source_lang):
        """使用 NLLB 翻譯成繁體中文"""
        try:
            # 設定來源語言代碼
            if source_lang == 'en':
                src_lang = "eng_Latn"
            elif source_lang == 'ja':
                src_lang = "jpn_Jpan"
            else:
                return "不支援的語言"
            
            # 設定 tokenizer 的語言
            self.tokenizer.src_lang = src_lang
            
            # 編碼輸入文字
            encoded = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            # 生成翻譯
            # NLLB 使用 convert_tokens_to_ids 而不是 lang_code_to_id
            with torch.no_grad():
                generated_tokens = self.translation_model.generate(
                    **encoded,
                    forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(self.target_lang),
                    max_length=512
                )
            
            # 解碼翻譯結果
            translated = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]
            return translated
            
        except Exception as e:
            return f"翻譯錯誤: {str(e)}"
    
    def start(self):
        """Start the translator"""
        self.running = True
        
        # Start audio capture thread
        capture_thread = threading.Thread(target=self.capture_audio)
        capture_thread.daemon = True
        capture_thread.start()
        
        # Start processing thread
        process_thread = threading.Thread(target=self.process_audio)
        process_thread.daemon = True
        process_thread.start()
        
        # Wait for user to stop
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print(f"\n{Fore.YELLOW}停止程式...{Style.RESET_ALL}")
            self.running = False
            time.sleep(1)
            self.audio.terminate()
            print(f"{Fore.CYAN}程式已結束{Style.RESET_ALL}")

def main():
    print(f"{Fore.CYAN}=== 即時語音翻譯工具（繁體中文版）==={Style.RESET_ALL}")
    print(f"{Fore.YELLOW}支援語言: 英文、日文 → 繁體中文{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}使用 NLLB-200 模型，直接輸出繁體中文{Style.RESET_ALL}")
    print(f"{Fore.YELLOW}按 Ctrl+C 停止程式{Style.RESET_ALL}\n")
    
    translator = RealTimeTranslator()
    translator.start()

if __name__ == "__main__":
    main()