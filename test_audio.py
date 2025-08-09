#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pyaudiowpatch as pyaudio
import numpy as np
import time

def list_audio_devices():
    """List all available audio devices"""
    p = pyaudio.PyAudio()
    
    print("=" * 60)
    print("可用的音訊裝置:")
    print("=" * 60)
    
    info = p.get_host_api_info_by_index(0)
    numdevices = info.get('deviceCount')
    
    for i in range(numdevices):
        device_info = p.get_device_info_by_host_api_device_index(0, i)
        if device_info.get('maxInputChannels') > 0:
            print(f"\n輸入裝置 #{i}:")
            print(f"  名稱: {device_info.get('name')}")
            print(f"  通道數: {device_info.get('maxInputChannels')}")
            print(f"  採樣率: {device_info.get('defaultSampleRate')} Hz")
            
            # Check if it's a loopback device
            if "loopback" in device_info.get('name').lower():
                print(f"  類型: 系統音訊 (WASAPI Loopback)")
            elif "microphone" in device_info.get('name').lower():
                print(f"  類型: 麥克風")
    
    print("\n" + "=" * 60)
    p.terminate()

def test_audio_capture(device_index, duration=3):
    """Test audio capture from a specific device"""
    p = pyaudio.PyAudio()
    
    device_info = p.get_device_info_by_index(device_index)
    print(f"\n測試裝置: {device_info.get('name')}")
    
    try:
        stream = p.open(
            format=pyaudio.paInt16,
            channels=min(2, device_info['maxInputChannels']),
            rate=int(device_info['defaultSampleRate']),
            input=True,
            input_device_index=device_index,
            frames_per_buffer=1024
        )
        
        print(f"錄音 {duration} 秒...")
        frames = []
        
        for _ in range(0, int(device_info['defaultSampleRate'] / 1024 * duration)):
            data = stream.read(1024, exception_on_overflow=False)
            frames.append(data)
            
            # Calculate and show volume level
            audio_data = np.frombuffer(data, dtype=np.int16)
            volume = np.abs(audio_data).mean()
            bar = "#" * int(volume / 100)
            print(f"\r音量: {bar:<50}", end="")
        
        print("\n錄音完成!")
        
        stream.stop_stream()
        stream.close()
        
        # Calculate average volume
        all_data = b''.join(frames)
        audio_array = np.frombuffer(all_data, dtype=np.int16)
        avg_volume = np.abs(audio_array).mean()
        
        if avg_volume > 100:
            print(f"✓ 成功捕捉到音訊 (平均音量: {avg_volume:.0f})")
        else:
            print(f"⚠ 音訊音量很低 (平均音量: {avg_volume:.0f})")
            
    except Exception as e:
        print(f"✗ 錯誤: {e}")
    
    p.terminate()

def main():
    print("即時語音翻譯工具 - 音訊測試")
    print("=" * 60)
    
    # List all devices
    list_audio_devices()
    
    # Ask user to test a device
    while True:
        try:
            device_id = input("\n輸入要測試的裝置編號 (或輸入 'q' 退出): ")
            
            if device_id.lower() == 'q':
                break
                
            device_id = int(device_id)
            test_audio_capture(device_id)
            
        except ValueError:
            print("請輸入有效的數字")
        except Exception as e:
            print(f"錯誤: {e}")
    
    print("\n測試結束")

if __name__ == "__main__":
    main()