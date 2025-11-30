"""
Smart Audio Buffer Manager
Handles buffer overflow with intelligent segmentation
Now supports disabling buffer limits via config
"""

import numpy as np
import threading
from collections import deque
from typing import Optional, Callable
import logging


class AudioBufferManager:
    """
    Manages audio buffering with automatic segmentation and overflow handling.
    
    Features:
    - Optional buffer limits (can be disabled for unlimited recording)
    - Automatic segmentation when limits are enabled
    - Thread-safe operations
    - Detailed statistics tracking
    """
    
    def __init__(self, config, logger: logging.Logger):
        """
        Initialize buffer manager
        
        Args:
            config: Configuration object with buffer settings
            logger: Logger instance for tracking
        """
        self.config = config
        self.logger = logger
        self.buffer = deque()
        self.lock = threading.Lock()
        
        # Check if buffer limits are enabled from config
        self.limits_enabled = config.ENABLE_BUFFER_LIMITS
        
        # Set buffer limits based on configuration
        if self.limits_enabled:
            self.soft_limit_seconds = config.SOFT_BUFFER_LIMIT
            self.hard_limit_seconds = config.HARD_BUFFER_LIMIT
            self.emergency_limit_seconds = config.EMERGENCY_BUFFER_LIMIT
            self.logger.info(
                f"✅ Buffer limits ENABLED - "
                f"Soft: {self.soft_limit_seconds}s, "
                f"Hard: {self.hard_limit_seconds}s, "
                f"Emergency: {self.emergency_limit_seconds}s"
            )
        else:
            # Set to infinity when disabled (effectively no limits)
            self.soft_limit_seconds = float('inf')
            self.hard_limit_seconds = float('inf')
            self.emergency_limit_seconds = float('inf')
            self.logger.info(
                "⚠️  Buffer limits DISABLED - unlimited buffer duration allowed"
            )
        
        self.sample_rate = config.SAMPLE_RATE
        self.total_samples = 0
        self.segments_created = 0
        self.overflows_handled = 0
    
    def add_chunk(self, audio_chunk: np.ndarray):
        """
        Add audio chunk to buffer (thread-safe)
        
        Args:
            audio_chunk: NumPy array of audio samples
        """
        with self.lock:
            self.buffer.append(audio_chunk.copy())
            self.total_samples += len(audio_chunk)
    
    def get_duration(self) -> float:
        """
        Get current buffer duration in seconds
        
        Returns:
            float: Duration in seconds
        """
        with self.lock:
            return self.total_samples / self.sample_rate
    
    def get_samples_count(self) -> int:
        """
        Get total samples in buffer
        
        Returns:
            int: Number of audio samples
        """
        with self.lock:
            return self.total_samples
    
    def check_overflow(self) -> Optional[str]:
        """
        Check buffer status and return action needed
        
        Returns:
            None: No action needed or limits disabled
            'warning': Approaching limit (informational only)
            'segment': Should segment buffer now
            'emergency': Must flush immediately
        """
        # If limits are disabled, never trigger overflow
        if not self.limits_enabled:
            return None
        
        duration = self.get_duration()
        
        if duration >= self.emergency_limit_seconds:
            self.logger.error(
                f"🚨 EMERGENCY: Buffer at {duration:.1f}s "
                f"(limit: {self.emergency_limit_seconds}s)"
            )
            return 'emergency'
        elif duration >= self.hard_limit_seconds:
            self.logger.warning(
                f"⚠️  Buffer reached hard limit: {duration:.1f}s "
                f"(limit: {self.hard_limit_seconds}s)"
            )
            return 'segment'
        elif duration >= self.soft_limit_seconds:
            self.logger.info(
                f"📊 Buffer approaching limit: {duration:.1f}s "
                f"(soft limit: {self.soft_limit_seconds}s)"
            )
            return 'warning'
        
        return None
    
    def get_buffer_copy(self) -> np.ndarray:
        """
        Get a copy of the current buffer as concatenated array
        
        Returns:
            np.ndarray: Concatenated audio data
        """
        with self.lock:
            if not self.buffer:
                return np.array([], dtype=np.float32)
            return np.concatenate(list(self.buffer))
    
    def clear(self):
        """Clear the buffer and reset counters"""
        with self.lock:
            self.buffer.clear()
            self.total_samples = 0
    
    def segment_buffer(self, max_duration: Optional[float] = None) -> list[np.ndarray]:
        """
        Segment buffer into chunks of max_duration.
        Useful for handling very long recordings.
        
        Args:
            max_duration: Maximum duration per segment in seconds.
                         If None, uses hard_limit or 10s default
        
        Returns:
            List of audio segments (NumPy arrays)
        """
        if max_duration is None:
            max_duration = self.hard_limit_seconds if self.limits_enabled else 10.0
        
        max_samples = int(max_duration * self.sample_rate)
        
        with self.lock:
            full_audio = self.get_buffer_copy()
            
            if len(full_audio) == 0:
                return []
            
            # Split into segments
            segments = []
            for i in range(0, len(full_audio), max_samples):
                segment = full_audio[i:i + max_samples]
                segments.append(segment)
            
            self.segments_created += len(segments)
            self.logger.info(
                f"✂️  Segmented buffer into {len(segments)} parts "
                f"(total: {len(full_audio)/self.sample_rate:.1f}s)"
            )
            
            return segments
    
    def handle_overflow(self, on_segment: Callable[[np.ndarray], None]) -> bool:
        """
        Handle buffer overflow by segmenting and calling callback.
        Only activates when buffer limits are enabled.
        
        Args:
            on_segment: Callback function to process each segment
                       Signature: on_segment(audio_data: np.ndarray) -> None
            
        Returns:
            bool: True if overflow was handled, False otherwise
        """
        # If limits disabled, never handle overflow
        if not self.limits_enabled:
            return False
        
        action = self.check_overflow()
        
        if action in ('segment', 'emergency'):
            self.overflows_handled += 1
            
            # Get current buffer
            full_audio = self.get_buffer_copy()
            
            if len(full_audio) == 0:
                return False
            
            # For emergency, use smaller segments to avoid processing issues
            segment_duration = 8.0 if action == 'segment' else 6.0
            
            segments = self.segment_buffer(max_duration=segment_duration)
            
            # Clear buffer before processing
            self.clear()
            
            # Process each segment
            for i, segment in enumerate(segments):
                self.logger.info(
                    f"⚙️  Processing overflow segment {i+1}/{len(segments)}"
                )
                try:
                    on_segment(segment)
                except Exception as e:
                    self.logger.error(
                        f"❌ Error processing segment {i+1}: {e}",
                        exc_info=True
                    )
            
            return True
        
        return False
    
    def get_stats(self) -> dict:
        """
        Get buffer statistics
        
        Returns:
            dict: Statistics including duration, samples, limits, etc.
        """
        return {
            'duration_seconds': self.get_duration(),
            'total_samples': self.total_samples,
            'chunks_in_buffer': len(self.buffer),
            'segments_created': self.segments_created,
            'overflows_handled': self.overflows_handled,
            'limits_enabled': self.limits_enabled,
            'soft_limit': self.soft_limit_seconds if self.limits_enabled else 'disabled',
            'hard_limit': self.hard_limit_seconds if self.limits_enabled else 'disabled',
            'emergency_limit': self.emergency_limit_seconds if self.limits_enabled else 'disabled'
        }
    
    def __repr__(self):
        """String representation"""
        status = "enabled" if self.limits_enabled else "disabled"
        return (
            f"AudioBufferManager(duration={self.get_duration():.1f}s, "
            f"limits={status})"
        )