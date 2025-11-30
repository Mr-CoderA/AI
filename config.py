"""
Production Configuration Management
Supports environment variables, config files, and defaults
"""

import os
import json
from pathlib import Path
from typing import Optional
import logging


class Config:
    """Centralized configuration with environment variable support"""
    
    def __init__(self, config_file: Optional[str] = None):
        # Load from file if provided
        self.config_data = {}
        if config_file and Path(config_file).exists():
            with open(config_file, 'r') as f:
                self.config_data = json.load(f)
        
        # Audio Configuration
        self.SAMPLE_RATE = self._get_int('SAMPLE_RATE', 16000)
        self.CHUNK_SIZE = self._get_int('CHUNK_SIZE', 1024)
        self.CHANNELS = self._get_int('CHANNELS', 1)
        self.BUFFER_DURATION = self._get_float('BUFFER_DURATION', 3.0)
        
        # Buffer Management Configuration (NEW)
        self.ENABLE_BUFFER_LIMITS = self._get_bool('ENABLE_BUFFER_LIMITS', True)
        self.SOFT_BUFFER_LIMIT = self._get_float('SOFT_BUFFER_LIMIT', 8.0)
        self.HARD_BUFFER_LIMIT = self._get_float('HARD_BUFFER_LIMIT', 12.0)
        self.EMERGENCY_BUFFER_LIMIT = self._get_float('EMERGENCY_BUFFER_LIMIT', 15.0)
        
        # VAD Configuration
        self.ENERGY_THRESHOLD = self._get_float('ENERGY_THRESHOLD', 0.01)
        self.MIN_SPEECH_DURATION = self._get_float('MIN_SPEECH_DURATION', 0.3)
        self.SILENCE_DURATION = self._get_float('SILENCE_DURATION', 1.2)
        self.SHORT_PAUSE_DURATION = self._get_float('SHORT_PAUSE_DURATION', 0.5)
        
        # Model Configuration
        self.WHISPER_MODEL = self._get_str('WHISPER_MODEL', 'small')
        self.WHISPER_DEVICE = self._get_str('WHISPER_DEVICE', 'cuda')
        self.WHISPER_COMPUTE_TYPE = self._get_str('WHISPER_COMPUTE_TYPE', 'float32')
        self.WHISPER_LANGUAGE = self._get_str('WHISPER_LANGUAGE', 'en')
        
        self.LLM_MODEL = self._get_str('LLM_MODEL', 'llama3.2:1b')
        self.LLM_HOST = self._get_str('LLM_HOST', 'http://localhost:11434')
        self.LLM_MAX_RETRIES = self._get_int('LLM_MAX_RETRIES', 3)
        
        self.TTS_LANG_CODE = self._get_str('TTS_LANG_CODE', 'a')
        self.TTS_VOICE = self._get_str('TTS_VOICE', 'af_heart')
        self.TTS_SPEED = self._get_float('TTS_SPEED', 1.0)
        self.TTS_SAMPLE_RATE = self._get_int('TTS_SAMPLE_RATE', 24000)
        
        # Processing Configuration
        self.NOISE_REDUCTION_ENABLED = self._get_bool('NOISE_REDUCTION_ENABLED', True)
        self.PROCESSING_RATE = self._get_int('PROCESSING_RATE', 48000)
        self.MAX_QUEUE_SIZE = self._get_int('MAX_QUEUE_SIZE', 10)
        self.MAX_CONSECUTIVE_ERRORS = self._get_int('MAX_CONSECUTIVE_ERRORS', 5)
        
        # Logging Configuration
        self.LOG_LEVEL = self._get_str('LOG_LEVEL', 'INFO')
        self.LOG_FILE = self._get_str('LOG_FILE', 'voice_assistant.log')
        self.LOG_TO_FILE = self._get_bool('LOG_TO_FILE', True)
        self.LOG_TO_CONSOLE = self._get_bool('LOG_TO_CONSOLE', True)
        
        # Health Check Configuration
        self.HEALTH_CHECK_ENABLED = self._get_bool('HEALTH_CHECK_ENABLED', True)
        self.HEALTH_CHECK_INTERVAL = self._get_int('HEALTH_CHECK_INTERVAL', 30)
        self.METRICS_ENABLED = self._get_bool('METRICS_ENABLED', True)
        
        # Performance Configuration
        self.CUDA_MEMORY_FRACTION = self._get_float('CUDA_MEMORY_FRACTION', 0.8)
        self.THREAD_POOL_SIZE = self._get_int('THREAD_POOL_SIZE', 4)
    
    def _get_str(self, key: str, default: str) -> str:
        """Get string config value from env or config file"""
        return os.getenv(key, self.config_data.get(key, default))
    
    def _get_int(self, key: str, default: int) -> int:
        """Get integer config value"""
        value = os.getenv(key, self.config_data.get(key, default))
        return int(value)
    
    def _get_float(self, key: str, default: float) -> float:
        """Get float config value"""
        value = os.getenv(key, self.config_data.get(key, default))
        return float(value)
    
    def _get_bool(self, key: str, default: bool) -> bool:
        """Get boolean config value"""
        value = os.getenv(key, self.config_data.get(key, default))
        if isinstance(value, bool):
            return value
        return str(value).lower() in ('true', '1', 'yes', 'on')
    
    def save_to_file(self, filepath: str):
        """Save current configuration to JSON file"""
        config_dict = {
            key: value for key, value in self.__dict__.items() 
            if not key.startswith('_') and key != 'config_data'
        }
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def __repr__(self):
        """String representation of config"""
        buffer_status = "enabled" if self.ENABLE_BUFFER_LIMITS else "disabled"
        return f"Config(model={self.LLM_MODEL}, device={self.WHISPER_DEVICE}, buffer_limits={buffer_status})"