"""
Kokoro TTS Streaming Module with CUDA Acceleration and Interrupt Support
A lightweight wrapper for Kokoro-82M TTS with word-by-word streaming
"""

import torch
import soundfile as sf
import numpy as np
from kokoro import KPipeline
from typing import Optional, Generator, Callable
import warnings
import threading
import queue
import time

try:
    import sounddevice as sd
    AUDIO_PLAYBACK_AVAILABLE = True
except ImportError:
    AUDIO_PLAYBACK_AVAILABLE = False
    warnings.warn("sounddevice not installed. Audio playback will not be available. Install with: pip install sounddevice")


class StreamingKokoroTTS:
    """
    Streaming TTS class for Kokoro-82M with CUDA acceleration
    
    Supports word-by-word streaming where words are buffered and spoken as natural sentences.
    """
    
    def __init__(
        self,
        lang_code: str = 'a',
        voice: str = 'af_heart',
        device: Optional[str] = None,
        sample_rate: int = 24000,
        low_latency: bool = False  # NEW: Enable for faster response
    ):
        self.lang_code = lang_code
        self.voice = voice
        self.sample_rate = sample_rate
        self.is_warmed_up = False
        
        self.word_buffer = []
        self.word_queue = queue.Queue()
        self.is_streaming = False
        self.stream_thread = None
        self.stop_streaming = False
        self.interrupt_flag = False
        self.is_speaking = False  # Track if actively generating/playing audio
        self.speaking_lock = threading.Lock()

        self.low_latency = low_latency
    
    # Configure timeouts based on latency preference
        if low_latency:
            self.idle_timeout = 0.15  # Speak quickly
            self.min_buffer_size = 3   # Smaller phrases
        else:
            self.idle_timeout = 0.25  # More natural pacing
            self.min_buffer_size = 5   # Fuller phrases
        
        # Auto-detect device with fallback
        if device is None:
            if torch.cuda.is_available():
                self.device = 'cuda'
                print(f"✅ CUDA available: Using {torch.cuda.get_device_name(0)}")
            else:
                self.device = 'cpu'
                print("⚠️ CUDA not available: Using CPU")
        else:
            self.device = device
        
        # Initialize pipeline with error handling
        print(f"Loading Kokoro TTS pipeline (lang={lang_code}, voice={voice})...")
        
        try:
            self.pipeline = KPipeline(lang_code=lang_code)
            
            # Try moving to CUDA
            if self.device == 'cuda':
                try:
                    self.pipeline.model = self.pipeline.model.to('cuda')
                    print("✅ Model moved to CUDA")
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print(f"⚠️ CUDA OOM: {e}")
                        print("🔄 Falling back to CPU...")
                        torch.cuda.empty_cache()
                        self.device = 'cpu'
                        # Model already on CPU by default, just update flag
                    else:
                        print(f"⚠️ Could not move model to CUDA: {e}")
                        self.device = 'cpu'
                except Exception as e:
                    print(f"⚠️ CUDA error: {e}")
                    self.device = 'cpu'
            
            print(f"✅ Streaming Kokoro TTS initialized on {self.device}")
            
        except Exception as e:
            print(f"❌ Failed to initialize TTS: {e}")
            raise RuntimeError(f"TTS initialization failed: {e}")
    
    def warmup(self, warmup_text: str = "Hello, this is a warmup test.") -> None:
        """Warm up the TTS model by running a test inference"""
        print("Warming up TTS model...")
        try:
            generator = self.pipeline(warmup_text, voice=self.voice, speed=1)
            for _, _, _ in generator:
                pass
            
            self.is_warmed_up = True
            print("✓ Model warmup complete")
        except Exception as e:
            print(f"⚠ Warmup failed: {e}")
            raise
    
        
    def _should_flush_buffer(self, buffer: list[str]) -> bool:
        """
        Decide when to flush buffer.
        Strategy: Flush on sentence endings or reasonable phrase length.
        """
        if not buffer:
            return False
        
        # Join to check content
        text = ' '.join(buffer).strip()
        if not text:
            return False
        
        # Always flush on sentence endings
        sentence_enders = ['.', '!', '?', '。', '！', '？']
        if any(text.endswith(ender) for ender in sentence_enders):
            return True
        
        # Flush on clause boundaries with enough context
        if len(buffer) >= 8:
            if text.endswith(',') or text.endswith(';') or text.endswith(':'):
                return True
        
        # Prevent buffer overflow - max 20 words
        if len(buffer) >= 20:
            return True
        
        return False

    
    
    
    def _streaming_worker(
        self,
        voice: Optional[str],
        speed: float,
        on_chunk: Optional[Callable[[str, np.ndarray], None]]
    ):
        """
        Worker thread that processes word queue and generates speech.
        """
        voice = voice or self.voice
        buffer = []
        last_word_time = time.time()
        FLUSH_TIMEOUT = 0.3
        
        print("🎵 TTS worker started")
        
        while True:
            # Check interrupt
            if self.interrupt_flag:
                print(f"🛑 TTS interrupted - clearing {self.word_queue.qsize()} queued, {len(buffer)} buffered")
                while not self.word_queue.empty():
                    try:
                        self.word_queue.get_nowait()
                    except queue.Empty:
                        break
                buffer = []
                self.interrupt_flag = False
                break
            
            # Try to get next word
            try:
                word = self.word_queue.get(timeout=0.05)
                
                # Sentinel value signals end of stream
                if word is None:
                    print(f"📭 Received stop signal (buffer has {len(buffer)} words)")
                    if buffer:
                        print(f"🎤 Speaking final: '{' '.join(buffer)}'")
                        self._speak_buffer(buffer, voice, speed, on_chunk)
                    break
                
                # Add word to buffer
                buffer.append(word)
                last_word_time = time.time()
                
                # Show buffer size for debugging
                if len(buffer) % 10 == 0:
                    print(f"📦 Buffer: {len(buffer)} words")
                
                # Check if we should flush buffer
                if self._should_flush_buffer(buffer):
                    self._speak_buffer(buffer, voice, speed, on_chunk)
                    buffer = []
                    last_word_time = time.time()
            
            except queue.Empty:
                # No new words - check if buffer should timeout
                if buffer:
                    idle_time = time.time() - last_word_time
                    
                    if idle_time >= FLUSH_TIMEOUT:
                        print(f"⏱️ Timeout flush: {len(buffer)} words after {idle_time:.2f}s idle")
                        self._speak_buffer(buffer, voice, speed, on_chunk)
                        buffer = []
                        last_word_time = time.time()
                
                # If stop was requested and nothing in buffer, exit
                if self.stop_streaming and not buffer:
                    print("✓ Stream stopped cleanly (no pending words)")
                    break
        
        self.is_streaming = False
        print("✓ TTS worker finished")
    
        
    def _speak_buffer(
        self,
        buffer: list[str],
        voice: str,
        speed: float,
        on_chunk: Optional[Callable[[str, np.ndarray], None]]
    ):
        """Generate and play speech for buffered words"""
        if not buffer or self.interrupt_flag:
            return
        
        text = ' '.join(buffer).strip()
        if not text:
            return
        
        # SET SPEAKING FLAG
        with self.speaking_lock:
            self.is_speaking = True
        
        print(f"🎤 Speaking: '{text}'")
        
        try:
            generator = self.pipeline(text, voice=voice, speed=speed)
            
            for gs, ps, audio in generator:
                # Check interrupt during generation
                if self.interrupt_flag:
                    print("🛑 Speech interrupted during generation")
                    sd.stop()
                    with self.speaking_lock:
                        self.is_speaking = False
                    return
                
                if AUDIO_PLAYBACK_AVAILABLE:
                    # Play audio
                    sd.play(audio, self.sample_rate)
                    
                    # Wait for playback with interrupt checks
                    duration = len(audio) / self.sample_rate
                    start = time.time()
                    
                    while time.time() - start < duration:
                        if self.interrupt_flag:
                            print("🛑 Playback interrupted")
                            sd.stop()
                            with self.speaking_lock:
                                self.is_speaking = False
                            return
                        time.sleep(0.01)  # Check every 10ms
                
                if on_chunk:
                    on_chunk(text, audio)
        
        except Exception as e:
            print(f"⚠️ Speech generation error: {e}")
        
        finally:
            # CLEAR SPEAKING FLAG
            with self.speaking_lock:
                self.is_speaking = False

        
    def interrupt(self):
        """Immediately stop speech and clear queue"""
        print("🛑 Interrupting TTS...")
        
        # Set interrupt flag
        self.interrupt_flag = True
        
        # Stop audio immediately
        sd.stop()
        
        # Clear queue
        while not self.word_queue.empty():
            try:
                self.word_queue.get_nowait()
            except queue.Empty:
                break
        
        # Clear CUDA cache if using GPU
        if self.device == 'cuda':
            try:
                import torch
                torch.cuda.empty_cache()
            except:
                pass
        
        print("✓ TTS interrupted")
    
    def start_stream(
        self,
        voice: Optional[str] = None,
        speed: float = 1.0,
        on_chunk: Optional[Callable[[str, np.ndarray], None]] = None
    ):
        """Start the streaming session"""
        if not AUDIO_PLAYBACK_AVAILABLE:
            raise ImportError("sounddevice not installed. Install with: pip install sounddevice")
        
        if not self.is_warmed_up:
            print("⚠️ Model not warmed up. Running warmup first...")
            self.warmup()
        
        if self.is_streaming:
            print("⚠️ Stream already active. Stopping it first...")
            self.stop_stream(wait=True)
        
        # Clear any remaining items in queue
        cleared = 0
        while not self.word_queue.empty():
            try:
                self.word_queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
        
        if cleared > 0:
            print(f"🗑️ Cleared {cleared} stale items from queue")
        
        self.stop_streaming = False
        self.interrupt_flag = False
        self.is_streaming = True
        
        # Start worker thread
        self.stream_thread = threading.Thread(
            target=self._streaming_worker,
            args=(voice, speed, on_chunk),
            daemon=True
        )
        self.stream_thread.start()
        
        print("✓ Streaming session started. Use add_word() to add words.")
    
    def add_word(self, word: str):
        """Add a word to the stream"""
        if not self.is_streaming:
            raise RuntimeError("Stream not started. Call start_stream() first.")
        
        if word and word.strip():  # Only add non-empty words
            self.word_queue.put(word)
            # Show queue size periodically (every 5 words)
            qsize = self.word_queue.qsize()
            if qsize % 5 == 0:
                print(f"📝 Queue size: {qsize}")
        
    def add_words(self, words: list[str]):
        """Add multiple words to the stream at once"""
        for word in words:
            self.add_word(word)
    
    
    
    def stop_stream(self, wait: bool = True):
        """
        Stop the streaming session cleanly.
        Waits for:
        1. Queue to drain (words sent to worker)
        2. Worker to finish speaking current phrase
        3. Worker thread to exit
        """
        if not self.is_streaming:
            print("ℹ️ Stream not active")
            return
        
        print("⏸️ Stopping TTS stream...")
        
        if wait:
            # Step 1: Wait for queue to drain
            queue_size = self.word_queue.qsize()
            if queue_size > 0:
                print(f"⏳ Waiting for {queue_size} words to be queued for speaking...")
                
                timeout = 30
                start_time = time.time()
                
                while not self.word_queue.empty() and (time.time() - start_time) < timeout:
                    time.sleep(0.1)
                    if self.interrupt_flag:
                        print("🛑 Interrupted while waiting for queue")
                        break
                
                if self.word_queue.empty():
                    print("✓ Queue drained")
                else:
                    print(f"⚠️ Queue still has {self.word_queue.qsize()} items after timeout")
            
            # Step 2: Wait for worker to finish speaking current phrase
            print("⏳ Waiting for current speech to finish...")
            timeout = 180
            start_time = time.time()
            
            while (time.time() - start_time) < timeout:
                with self.speaking_lock:
                    is_speaking = self.is_speaking
                
                if not is_speaking:
                    break
                
                time.sleep(0.1)
                
                if self.interrupt_flag:
                    print("🛑 Interrupted while waiting for speech to finish")
                    break
            
            if not is_speaking:
                print("✓ Speech completed")
            else:
                print("⚠️ Speech still in progress after timeout")
        
        # Step 3: Signal worker to stop
        self.stop_streaming = True
        
        # Send sentinel to trigger worker exit
        try:
            self.word_queue.put(None, timeout=1.0)
        except queue.Full:
            print("⚠️ Could not send stop signal - queue full")
        
        # Step 4: Wait for worker thread
        if wait and self.stream_thread:
            print("⏳ Waiting for TTS worker to exit...")
            self.stream_thread.join(timeout=3)  # Reduced timeout since work is done
            
            if self.stream_thread.is_alive():
                print("⚠️ TTS worker didn't exit - forcing interrupt")
                self.interrupt_flag = True
                self.stream_thread.join(timeout=1)
        
        # Step 5: Wait for audio device
        try:
            sd.wait()
        except Exception as e:
            print(f"⚠️ Error waiting for audio: {e}")
        
        # Reset state
        self.interrupt_flag = False
        self.is_streaming = False
        self.stop_streaming = False
        with self.speaking_lock:
            self.is_speaking = False
        
        print("✓ TTS stopped")

        
    def stream_to_speaker(
        self,
        words: list[str],
        voice: Optional[str] = None,
        speed: float = 1.0,
        on_chunk: Optional[Callable[[str, np.ndarray], None]] = None
    ):
        """Convenience method: Stream a list of words"""
        self.start_stream(voice=voice, speed=speed, on_chunk=on_chunk)
        self.add_words(words)
        self.stop_stream(wait=True)
    
    def generate_stream(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
        split_pattern: str = r'\n+'
    ) -> Generator[tuple[str, str, np.ndarray], None, None]:
        """Generate audio stream from text"""
        if not self.is_warmed_up:
            print("⚠ Model not warmed up. Running warmup first...")
            self.warmup()
        
        voice = voice or self.voice
        
        try:
            generator = self.pipeline(
                text,
                voice=voice,
                speed=speed,
                split_pattern=split_pattern
            )
            
            for i, (gs, ps, audio) in enumerate(generator):
                yield gs, ps, audio
                
        except Exception as e:
            print(f"✗ Audio generation failed: {e}")
            raise
    
    def save_audio(self, audio: np.ndarray, path: str) -> None:
        """Save audio to file"""
        try:
            sf.write(path, audio, self.sample_rate)
            print(f"✓ Audio saved to: {path}")
        except Exception as e:
            print(f"✗ Failed to save audio: {e}")
            raise
    
    def text_to_speech(
        self,
        text: str,
        voice: Optional[str] = None,
        speed: float = 1.0
    ):
        """Simple text-to-speech (non-streaming)"""
        if not self.is_warmed_up:
            self.warmup()
        
        voice = voice or self.voice
        
        try:
            generator = self.pipeline(text, voice=voice, speed=speed)
            
            for gs, ps, audio in generator:
                if AUDIO_PLAYBACK_AVAILABLE:
                    sd.play(audio, self.sample_rate)
                    sd.wait()
                    
        except Exception as e:
            print(f"✗ TTS failed: {e}")
            raise