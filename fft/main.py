# ========================
# File: noise_reduction.py
# ========================

import numpy as np
from scipy.signal import resample_poly
from df import enhance, init_df
import torch
import queue
import threading


class NoiseReducer:
    """
    Real-time noise reduction module using DeepFilterNet
    """
    
    def __init__(self, input_rate=16000, processing_rate=48000):
        """
        Initialize the noise reducer
        
        Args:
            input_rate: Input sample rate in Hz (default: 16000)
            processing_rate: Internal processing rate in Hz (default: 48000)
        """
        self.input_rate = input_rate
        self.processing_rate = processing_rate
        
        # Initialize DeepFilterNet model
        self.model, self.df_state, _ = init_df(
            post_filter=True,
        )
        
        # Queue for input audio
        self.input_q = queue.Queue()
        
        # Processing thread
        self.running = False
        self.thread = None
        
        # Callback for processed audio
        self.output_callback = None
        
    
    def set_output_callback(self, callback):
        """
        Set a callback function to receive enhanced audio
        
        Args:
            callback: Function that takes numpy array as input
        """
        self.output_callback = callback
    
    def process_audio(self, audio_chunk):
        """
        Add audio chunk to processing queue
        
        Args:
            audio_chunk: numpy array of audio samples
        """
        if self.running:
            self.input_q.put(audio_chunk.copy())
    
    def _processing_loop(self):
        """Internal processing thread loop"""
        while self.running:
            try:
                x = self.input_q.get(timeout=0.1)
            except queue.Empty:
                continue
            
            # (1) Upsample to processing rate
            x_up = resample_poly(
                x, 
                self.processing_rate, 
                self.input_rate
            ).astype(np.float32)
            
            # (2) Convert to tensor with batch dimension
            x_tensor = torch.from_numpy(x_up).float().unsqueeze(0)
            
            # (3) Apply DeepFilterNet enhancement
            y_tensor = enhance(self.model, self.df_state, x_tensor)
            
            # (4) Convert back to numpy
            y_up = y_tensor.squeeze(0).cpu().numpy().astype(np.float32)
            
            # (5) Downsample back to input rate
            y = resample_poly(
                y_up, 
                self.input_rate, 
                self.processing_rate
            ).astype(np.float32)
            
            # (6) Send to callback if set
            if self.output_callback:
                self.output_callback(y)
    
    def start(self):
        """Start the processing thread"""
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._processing_loop, daemon=True)
            self.thread.start()
            print("🔊 Noise reduction started")
    
    def stop(self):
        """Stop the processing thread"""
        if self.running:
            self.running = False
            if self.thread:
                self.thread.join(timeout=2)
            print("🛑 Noise reduction stopped")
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()