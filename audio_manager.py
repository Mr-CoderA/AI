"""
Robust Audio Device Manager
Handles device failures, reconnections, and fallbacks
"""

import sounddevice as sd
import numpy as np
import time
import threading
from typing import Optional, Callable, List
from dataclasses import dataclass
import logging


@dataclass
class AudioDeviceInfo:
    """Audio device information"""
    index: int
    name: str
    channels: int
    sample_rate: float
    is_input: bool
    is_default: bool


class AudioDeviceManager:
    """
    Manages audio input with automatic recovery and device fallback
    """
    
    def __init__(self, config, logger: logging.Logger):
        self.config = config
        self.logger = logger
        self.stream = None
        self.current_device = None
        self.callback = None
        self.running = False
        self.recovery_attempts = 0
        self.max_recovery_attempts = 5
        self.recovery_backoff = 1.0  # seconds
        self.monitor_thread = None
        
    def list_input_devices(self) -> List[AudioDeviceInfo]:
        """List all available input devices"""
        devices = []
        try:
            device_list = sd.query_devices()
            for idx, device in enumerate(device_list):
                if device['max_input_channels'] > 0:
                    devices.append(AudioDeviceInfo(
                        index=idx,
                        name=device['name'],
                        channels=device['max_input_channels'],
                        sample_rate=device['default_samplerate'],
                        is_input=True,
                        is_default=(idx == sd.default.device[0])
                    ))
        except Exception as e:
            self.logger.error(f"Failed to list devices: {e}")
        
        return devices
    
    def get_best_device(self) -> Optional[AudioDeviceInfo]:
        """Get the best available input device"""
        devices = self.list_input_devices()
        
        if not devices:
            self.logger.error("No input devices found")
            return None
        
        # Try to find default device first
        for device in devices:
            if device.is_default:
                self.logger.info(f"Using default device: {device.name}")
                return device
        
        # Fallback to first available device
        self.logger.warning(f"No default device, using: {devices[0].name}")
        return devices[0]
    
    def _audio_callback(self, indata, frames, time_info, status):
        """Internal audio callback with error handling"""
        try:
            if status:
                # Log status but don't crash
                if status.input_overflow:
                    self.logger.warning("Audio input overflow detected")
                elif status.input_underflow:
                    self.logger.warning("Audio input underflow detected")
                else:
                    self.logger.warning(f"Audio status: {status}")
            
            # Call user callback if set
            if self.callback and self.running:
                self.callback(indata, frames, time_info, status)
                
        except Exception as e:
            self.logger.error(f"Error in audio callback: {e}", exc_info=True)
            # Don't crash the audio stream
    
    def start_stream(
        self,
        callback: Callable,
        device: Optional[int] = None,
        samplerate: int = None,
        channels: int = None,
        blocksize: int = None
    ) -> bool:
        """
        Start audio stream with automatic device selection
        
        Returns:
            bool: True if stream started successfully
        """
        self.callback = callback
        samplerate = samplerate or self.config.SAMPLE_RATE
        channels = channels or self.config.CHANNELS
        blocksize = blocksize or self.config.CHUNK_SIZE
        
        # Get device if not specified
        if device is None:
            device_info = self.get_best_device()
            if not device_info:
                return False
            device = device_info.index
        
        try:
            self.logger.info(f"Starting audio stream on device {device}")
            self.stream = sd.InputStream(
                device=device,
                samplerate=samplerate,
                blocksize=blocksize,
                channels=channels,
                dtype='float32',
                callback=self._audio_callback
            )
            self.stream.start()
            self.current_device = device
            self.running = True
            self.recovery_attempts = 0
            
            self.logger.info("✅ Audio stream started successfully")
            
            # Start device monitoring
            self._start_monitoring()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to start audio stream: {e}", exc_info=True)
            return False
    
    def _start_monitoring(self):
        """Start background device monitoring"""
        if self.monitor_thread is None or not self.monitor_thread.is_alive():
            self.monitor_thread = threading.Thread(
                target=self._monitoring_loop,
                daemon=True
            )
            self.monitor_thread.start()
    
    def _monitoring_loop(self):
        """Monitor stream health and attempt recovery if needed"""
        while self.running:
            try:
                time.sleep(5)  # Check every 5 seconds
                
                if not self.running:
                    break
                
                # Check if stream is still active
                if self.stream and not self.stream.active:
                    self.logger.warning("Audio stream became inactive, attempting recovery...")
                    self._attempt_recovery()
                    
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
    
    def _attempt_recovery(self) -> bool:
        """Attempt to recover from stream failure"""
        if self.recovery_attempts >= self.max_recovery_attempts:
            self.logger.error(
                f"Maximum recovery attempts ({self.max_recovery_attempts}) reached. "
                "Manual intervention required."
            )
            return False
        
        self.recovery_attempts += 1
        backoff = self.recovery_backoff * (2 ** (self.recovery_attempts - 1))
        
        self.logger.info(
            f"Recovery attempt {self.recovery_attempts}/{self.max_recovery_attempts} "
            f"(waiting {backoff:.1f}s)"
        )
        
        time.sleep(backoff)
        
        # Stop existing stream
        try:
            if self.stream:
                self.stream.stop()
                self.stream.close()
        except:
            pass
        
        # Try to restart with same device
        success = self.start_stream(
            callback=self.callback,
            device=self.current_device
        )
        
        if success:
            self.logger.info("✅ Audio stream recovered successfully")
            return True
        
        # Try with different device
        self.logger.warning("Failed to recover with same device, trying alternatives...")
        devices = self.list_input_devices()
        
        for device_info in devices:
            if device_info.index != self.current_device:
                self.logger.info(f"Trying device: {device_info.name}")
                success = self.start_stream(
                    callback=self.callback,
                    device=device_info.index
                )
                if success:
                    self.logger.info(f"✅ Recovered using alternate device: {device_info.name}")
                    return True
        
        self.logger.error("Failed to recover audio stream with any available device")
        return False
    
    def stop_stream(self):
        """Stop audio stream gracefully"""
        self.running = False
        
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
                self.logger.info("Audio stream stopped")
            except Exception as e:
                self.logger.error(f"Error stopping stream: {e}")
            finally:
                self.stream = None
        
        # Wait for monitor thread
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=2)
    
    def is_active(self) -> bool:
        """Check if stream is currently active"""
        return self.stream is not None and self.stream.active and self.running
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_stream()