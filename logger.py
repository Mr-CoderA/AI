"""
Production Logging System
Structured logging with file rotation and multiple handlers
"""

import logging
import sys
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from pathlib import Path
from datetime import datetime
import json


class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured JSON logs"""
    
    def format(self, record):
        log_data = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add exception info if present
        if record.exc_info:
            log_data['exception'] = self.formatException(record.exc_info)
        
        # Add custom fields
        if hasattr(record, 'user_id'):
            log_data['user_id'] = record.user_id
        if hasattr(record, 'session_id'):
            log_data['session_id'] = record.session_id
        
        return json.dumps(log_data)


class ColoredConsoleFormatter(logging.Formatter):
    """Colored console output for better readability"""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        
        # Format: [TIME] LEVEL - MODULE - MESSAGE
        time_str = datetime.now().strftime('%H:%M:%S')
        formatted = f"{color}[{time_str}] {record.levelname:8s}{reset} - {record.module:15s} - {record.getMessage()}"
        
        if record.exc_info:
            formatted += f"\n{self.formatException(record.exc_info)}"
        
        return formatted


def setup_logger(name: str, config) -> logging.Logger:
    """
    Setup production-grade logger with multiple handlers
    
    Args:
        name: Logger name
        config: Config object with logging settings
    
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, config.LOG_LEVEL.upper()))
    logger.handlers.clear()  # Remove any existing handlers
    
    # Console Handler (colored)
    if config.LOG_TO_CONSOLE:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(ColoredConsoleFormatter())
        logger.addHandler(console_handler)
    
    # File Handler (rotating, structured JSON)
    if config.LOG_TO_FILE:
        log_dir = Path('logs')
        log_dir.mkdir(exist_ok=True)
        
        # Rotating file handler (10MB per file, keep 5 backups)
        file_handler = RotatingFileHandler(
            log_dir / config.LOG_FILE,
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(StructuredFormatter())
        logger.addHandler(file_handler)
        
        # Separate error log
        error_handler = RotatingFileHandler(
            log_dir / 'errors.log',
            maxBytes=10*1024*1024,
            backupCount=5
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(StructuredFormatter())
        logger.addHandler(error_handler)
    
    return logger


class MetricsLogger:
    """Performance metrics tracker"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.metrics = {
            'transcriptions': 0,
            'llm_calls': 0,
            'tts_calls': 0,
            'errors': 0,
            'interrupts': 0,
            'avg_transcription_time': 0.0,
            'avg_llm_response_time': 0.0,
            'avg_tts_generation_time': 0.0
        }
        self.start_time = datetime.now()
    
    def increment(self, metric: str):
        """Increment a counter metric"""
        if metric in self.metrics:
            self.metrics[metric] += 1
    
    def record_time(self, metric: str, duration: float):
        """Record timing metric with exponential moving average"""
        if metric in self.metrics:
            alpha = 0.3  # Smoothing factor
            self.metrics[metric] = alpha * duration + (1 - alpha) * self.metrics[metric]
    
    def log_summary(self):
        """Log metrics summary"""
        uptime = (datetime.now() - self.start_time).total_seconds()
        self.logger.info(
            f"Metrics Summary - Uptime: {uptime:.0f}s, "
            f"Transcriptions: {self.metrics['transcriptions']}, "
            f"LLM Calls: {self.metrics['llm_calls']}, "
            f"TTS Calls: {self.metrics['tts_calls']}, "
            f"Errors: {self.metrics['errors']}"
        )
    
    def get_metrics(self) -> dict:
        """Get current metrics snapshot"""
        return {
            **self.metrics,
            'uptime_seconds': (datetime.now() - self.start_time).total_seconds()
        }