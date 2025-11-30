import sounddevice as sd
import numpy as np
from fft import NoiseReducer
from stt import STT
import queue
import threading
from llm import LLM
from tts import StreamingKokoroTTS
import time
from datetime import datetime

# Production modules
from config import Config
from logger import setup_logger, MetricsLogger
from health_check import HealthChecker
from audio_manager import AudioDeviceManager
from audio_buffer_manager import AudioBufferManager

# NEW: Import sentence splitter
from sentence_splitter import StreamingSentenceSplitter

# ============================================================================
# CONFIGURATION & INITIALIZATION
# ============================================================================

# Initialize configuration (looks for config.json, falls back to env vars/defaults)
try:
    config = Config(config_file='config.json')
except Exception as e:
    print(f"⚠️ Could not load config file, using defaults: {e}")
    config = Config()

# Setup logging system
logger = setup_logger('voice_assistant', config)
metrics = MetricsLogger(logger)

logger.info("="*60)
logger.info("Voice Assistant Starting")
logger.info(f"Configuration: {config}")
logger.info("="*60)

# Audio configuration from config
IN_RATE = config.SAMPLE_RATE
CHUNK = config.CHUNK_SIZE
CHANNELS = config.CHANNELS
BUFFER_DURATION = config.BUFFER_DURATION

# VAD parameters from config
ENERGY_THRESHOLD = config.ENERGY_THRESHOLD
MIN_SPEECH_DURATION = config.MIN_SPEECH_DURATION
SILENCE_DURATION = config.SILENCE_DURATION
SHORT_PAUSE_DURATION = config.SHORT_PAUSE_DURATION

# Processing configuration
MAX_QUEUE_SIZE = config.MAX_QUEUE_SIZE

# ============================================================================
# COMPONENT INITIALIZATION
# ============================================================================

logger.info("Initializing components...")

# Initialize Noise Reducer
try:
    if config.NOISE_REDUCTION_ENABLED:
        noise_reducer = NoiseReducer(
            input_rate=IN_RATE,
            processing_rate=config.PROCESSING_RATE
        )
        logger.info("✅ Noise reducer initialized")
    else:
        noise_reducer = None
        logger.info("⚠️ Noise reduction disabled")
except Exception as e:
    logger.error(f"Failed to initialize noise reducer: {e}", exc_info=True)
    raise

# Initialize STT
try:
    stt = STT(
        model=config.WHISPER_MODEL,
        device=config.WHISPER_DEVICE,
        compute_type=config.WHISPER_COMPUTE_TYPE,
        language=config.WHISPER_LANGUAGE
    )
    logger.info(f"✅ STT initialized (model={config.WHISPER_MODEL}, device={config.WHISPER_DEVICE})")
except Exception as e:
    logger.error(f"Failed to initialize STT: {e}", exc_info=True)
    raise

# Initialize LLM
try:
    llm = LLM(
        model=config.LLM_MODEL,
        host=config.LLM_HOST,
        max_retries=config.LLM_MAX_RETRIES
    )
    llm.warmup()
    logger.info(f"✅ LLM initialized and warmed up (model={config.LLM_MODEL})")
except Exception as e:
    logger.error(f"Failed to initialize LLM: {e}", exc_info=True)
    raise

# Initialize TTS
try:
    tts = StreamingKokoroTTS(
        lang_code=config.TTS_LANG_CODE,
        voice=config.TTS_VOICE,
        sample_rate=config.TTS_SAMPLE_RATE
    )
    tts.warmup()
    logger.info(f"✅ TTS initialized and warmed up (voice={config.TTS_VOICE})")
except Exception as e:
    logger.error(f"Failed to initialize TTS: {e}", exc_info=True)
    raise

# NEW: Initialize Sentence Splitter
try:
    sentence_splitter = StreamingSentenceSplitter(
        language='en',
        device='cuda',  # GPU acceleration on GTX 1060
        cache_dir='./models/deep-eos',
        window_size=5,
        min_buffer_size=30,
        logger=logger
    )
    logger.info("✅ Sentence splitter initialized with GPU acceleration")
except Exception as e:
    logger.warning(f"Failed to initialize sentence splitter: {e}")
    sentence_splitter = None
    logger.warning("⚠️ Continuing without sentence splitter (will use fallback)")

# ============================================================================
# HEALTH MONITORING SETUP
# ============================================================================

health_checker = HealthChecker(config, logger)

def check_stt_health():
    """Check if STT model is responsive"""
    return stt.model is not None

def check_llm_health():
    """Check if LLM is responsive"""
    try:
        llm.client.list()
        return True
    except:
        return False

def check_tts_health():
    """Check if TTS model is loaded"""
    return tts.pipeline is not None

health_checker.register_check("stt", check_stt_health)
health_checker.register_check("llm", check_llm_health)
health_checker.register_check("tts", check_tts_health)

logger.info("✅ All components initialized successfully")
logger.info("✅ Health monitoring configured")

# ============================================================================
# SHARED STATE & SYNCHRONIZATION
# ============================================================================

# Buffer for accumulating audio
audio_buffer_manager = AudioBufferManager(config, logger)
speech_detected = False
silence_counter = 0
continuous_silence_counter = 0
speech_counter = 0
last_chunk_had_speech = False 
buffer_lock = threading.Lock()
transcription_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)
complete_context = []
session_context = []
is_transcribing = False
llm_stream_active = False
should_stop_llm = False
should_stop_tts = False
state_lock = threading.Lock()

def calculate_rms(audio):
    """Calculate RMS energy of audio signal"""
    return np.sqrt(np.mean(audio**2))


def is_speech(audio, threshold=ENERGY_THRESHOLD):
    """Simple energy-based voice activity detection"""
    rms = calculate_rms(audio)
    return rms > threshold


def transcription_worker():
    global complete_context, is_transcribing, session_context
    
    consecutive_errors = 0
    max_consecutive_errors = config.MAX_CONSECUTIVE_ERRORS
    
    while True:
        try:
            audio_data = transcription_queue.get()
            if audio_data is None:
                break
            
            if calculate_rms(audio_data) > ENERGY_THRESHOLD:
                logger.info("Transcribing speech segment...")
                
                transcription_start = time.time()

                with state_lock:
                    is_transcribing = True
                
                try:
                    segments = stt.transcribe(audio_data)
                    consecutive_errors = 0
                    
                    metrics.record_time('avg_transcription_time', time.time() - transcription_start)
                    metrics.increment('transcriptions')

                    has_content = False
                    transcribed_texts = []
                    
                    for segment in segments:
                        if len(segment.text.strip()) > 1 and segment.text.strip().lower() not in ['you', 'thank you.']:
                            logger.debug(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
                            transcribed_texts.append(segment.text)
                            has_content = True
                    
                    if has_content:
                        with state_lock:
                            complete_context.extend(transcribed_texts)
                            session_context.extend(transcribed_texts)
                    else:
                        logger.warning("No meaningful speech detected in segment")
                    
                    del audio_data
                        
                except Exception as transcribe_error:
                    consecutive_errors += 1
                    metrics.increment('errors')
                    logger.error(f"❌ Transcription failed (error {consecutive_errors}/{max_consecutive_errors}): {transcribe_error}")
                    
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except:
                        pass
                    
                    if consecutive_errors >= max_consecutive_errors:
                        logger.error("🚨 Too many consecutive transcription errors. System may be unstable.")
                
                finally:
                    with state_lock:
                        is_transcribing = False
            else:
                logger.warning("⚠️ Skipped low-energy segment")
                del audio_data
                
        except Exception as e:
            consecutive_errors += 1
            logger.error(f"❌ Worker thread error (error {consecutive_errors}/{max_consecutive_errors}): {e}")
            
            with state_lock:
                is_transcribing = False
            
            if consecutive_errors >= max_consecutive_errors:
                logger.error("🚨 Worker thread unstable. Continuing but errors persist.")


# Start transcription worker thread
transcription_thread = threading.Thread(target=transcription_worker, daemon=True)
transcription_thread.start()


# NEW: Fallback word accumulator if sentence splitter fails
class WordAccumulator:
    """
    Fallback accumulator for when sentence splitter is unavailable.
    """
    
    def __init__(self):
        self.buffer = ""
    
    def add_token(self, token: str) -> list:
        """Add token and return complete phrases"""
        self.buffer += token
        phrases_to_send = []
        
        if len(self.buffer.strip()) <= 1:
            return phrases_to_send
        
        # Sentence endings
        sentence_enders = ['. ', '! ', '? ', '.\n', '!\n', '?\n']
        for ender in sentence_enders:
            if self.buffer.endswith(ender):
                phrases_to_send.append(self.buffer.strip())
                self.buffer = ""
                return phrases_to_send
        
        # Clause boundaries
        clause_markers = [', ', '; ', ': ', ',\n', ';\n', ':\n']
        for marker in clause_markers:
            if self.buffer.endswith(marker):
                words = self.buffer.strip().split()
                if len(words) >= 4:
                    phrases_to_send.append(self.buffer.strip())
                    self.buffer = ""
                    return phrases_to_send
        
        # Multiple spaces
        if '  ' in self.buffer or '\n' in self.buffer:
            parts = self.buffer.replace('\n', ' ').split('  ')
            
            if len(parts) > 1:
                for part in parts[:-1]:
                    if part.strip() and len(part.strip()) > 1:
                        phrases_to_send.append(part.strip())
                self.buffer = parts[-1]
        
        # Regular space - 8-10 words
        elif ' ' in self.buffer:
            words = self.buffer.strip().split()
            
            if len(words) >= 10:
                chunk = ' '.join(words[:8])
                phrases_to_send.append(chunk)
                remaining = ' '.join(words[8:])
                self.buffer = remaining + (' ' if self.buffer.endswith(' ') else '')
        
        return phrases_to_send
    
    def flush(self) -> str:
        """Get remaining content"""
        content = self.buffer.strip()
        self.buffer = ""
        
        if len(content) <= 1:
            return ""
        
        return content


def on_enhanced_audio(audio):
    """Callback for enhanced audio output with VAD"""
    global speech_detected, is_transcribing, silence_counter, speech_counter
    global continuous_silence_counter, last_chunk_had_speech
    global session_context, llm_stream_active, should_stop_llm

    has_speech = is_speech(audio)
    chunk_duration = len(audio) / IN_RATE
    
    with buffer_lock:
        if has_speech:
            speech_counter += chunk_duration
            silence_counter = 0
            continuous_silence_counter = 0
            last_chunk_had_speech = True
            
            # Interrupt LLM if speaking
            with state_lock:
                should_interrupt = llm_stream_active and not is_transcribing
            
            if should_interrupt:
                logger.warning("Speech detected - interrupting LLM...")
                metrics.increment('interrupts')
                with state_lock:
                    should_stop_llm = True
                    should_stop_tts = True
                tts.interrupt()
            
            if not speech_detected:
                speech_detected = True
                session_context = []
                logger.info("Speech detected, recording...")
            
            audio_buffer_manager.add_chunk(audio)
            
            # Check for overflow
            def process_overflow_segment(segment):
                """Process a segment from overflow"""
                try:
                    transcription_queue.put_nowait(segment)
                except queue.Full:
                    logger.warning("Transcription queue full during overflow, dropping segment")
            
            if audio_buffer_manager.handle_overflow(process_overflow_segment):
                logger.warning("Buffer overflow handled, created segments for processing")
                speech_detected = False
                speech_counter = 0
            
        elif speech_detected:
            # In speech segment but current chunk is silent
            silence_counter += chunk_duration
            
            if not last_chunk_had_speech:
                continuous_silence_counter += chunk_duration
            else:
                continuous_silence_counter = chunk_duration
            
            last_chunk_had_speech = False
            audio_buffer_manager.add_chunk(audio)
            
            # Handle silence
            if continuous_silence_counter < SHORT_PAUSE_DURATION:
                pass  # Short pause, keep recording
            elif continuous_silence_counter >= SILENCE_DURATION:
                # Long silence, end segment
                if speech_counter >= MIN_SPEECH_DURATION:
                    logger.info(f"Speech segment ended ({speech_counter:.1f}s)")
                    
                    full_audio = audio_buffer_manager.get_buffer_copy()
                    duration = len(full_audio) / IN_RATE
                    
                    try:
                        transcription_queue.put_nowait(full_audio)
                        logger.debug(f"✅ Audio queued ({duration:.1f}s)")
                    except queue.Full:
                        logger.warning("⚠️ Transcription queue full")
                        try:
                            dropped = transcription_queue.get_nowait()
                            logger.warning("Dropped oldest item from queue")
                            transcription_queue.put_nowait(full_audio)
                            logger.info("✅ Audio queued after making room")
                        except Exception as e:
                            logger.error(f"❌ Could not manage queue overflow: {e}")
                else:
                    logger.info(f"Speech too short ({speech_counter:.1f}s), discarding")
                
                # Reset state
                audio_buffer_manager.clear()
                speech_detected = False
                speech_counter = 0
                silence_counter = 0
                continuous_silence_counter = 0
                last_chunk_had_speech = False


# Audio input callback
def audio_callback(indata, frames, time_info, status):
    """Audio input callback with error handling"""
    try:
        if noise_reducer:
            noise_reducer.process_audio(indata[:, 0])
        else:
            on_enhanced_audio(indata[:, 0])
    except Exception as e:
        logger.error(f"Error in audio callback: {e}")
        metrics.increment('errors')


# Start health monitoring
health_checker.start()

# Initialize audio device manager
logger.info("🎤 Initializing real-time transcription system...")
logger.info(f"📊 Energy threshold: {ENERGY_THRESHOLD}")
logger.info(f"⏱️  Min speech duration: {MIN_SPEECH_DURATION}s")
logger.info(f"🤫 Silence duration: {SILENCE_DURATION}s")
logger.info(f"⏸️  Short pause: {SHORT_PAUSE_DURATION}s")

audio_manager = AudioDeviceManager(config, logger)
devices = audio_manager.list_input_devices()

logger.info("\n📱 Available audio input devices:")
for device in devices:
    default_marker = " (DEFAULT)" if device.is_default else ""
    logger.info(
        f"  [{device.index}] {device.name}{default_marker} "
        f"({device.channels} channels, {device.sample_rate}Hz)"
    )

# Register audio device health check
def check_audio_health():
    return audio_manager.is_active()

health_checker.register_check("audio_device", check_audio_health)

# Start noise reduction if enabled
if noise_reducer:
    noise_reducer.set_output_callback(on_enhanced_audio)
    noise_reducer.start()
    logger.info("✅ Noise reduction started")

# Start audio stream
success = audio_manager.start_stream(
    callback=audio_callback,
    samplerate=IN_RATE,
    channels=CHANNELS,
    blocksize=CHUNK
)

if not success:
    logger.error("❌ Failed to start audio stream. Please check your audio devices.")
    exit(1)

logger.info("✅ Real-time transcription active. Speak to begin!")
logger.info("Press Ctrl+C to stop.\n")

try:
    last_ready_state = False
    last_buffer_stats_time = time.time()

    while True:
        # Log buffer stats periodically (every 60 seconds)
        if time.time() - last_buffer_stats_time > 60:
            stats = audio_buffer_manager.get_stats()
            logger.info(f"📊 Buffer stats: {stats}")
            last_buffer_stats_time = time.time()
        
        # Check audio device health
        if not audio_manager.is_active():
            logger.error("⚠️ Audio stream is not active!")
            metrics.increment('errors')
        
        with state_lock:
            ready_to_send = (not is_transcribing and 
                            not speech_detected and 
                            len(session_context) > 0 and
                            not llm_stream_active)
            
            if ready_to_send:
                session_context_copy = session_context.copy()

        if ready_to_send and not last_ready_state:
            # Ensure TTS is fully stopped before starting new session
            if tts.is_streaming:
                logger.warning("Stopping previous TTS stream...")
                tts.stop_stream(wait=True)
            
            logger.info("="*60)
            logger.info("Ready to send to LLM")
            logger.info(f"Session context: {session_context_copy}")
            logger.info("="*60)
            
            with state_lock:
                should_stop_llm = False
                llm_stream_active = True

            user_message = " ".join(session_context_copy).strip()
            logger.info(f"User: {user_message}")
            print("🤖 Assistant: ", end="")

            assistant_response = ""
            llm_start = time.time()

            try:
                stream = llm.stream_generate(user_message, use_history=True)
                
                tts.start_stream()
                tts_start = time.time()
                chunk_count = 0
                
                # NEW: Use sentence splitter if available, otherwise use WordAccumulator
                if sentence_splitter:
                    sentence_splitter.reset()
                    logger.debug("Using sentence splitter for LLM output")
                else:
                    word_acc = WordAccumulator()
                    logger.debug("Using fallback WordAccumulator")
                
                for chunk in stream:
                    with state_lock:
                        should_stop = should_stop_llm
                    
                    if should_stop:
                        logger.warning("LLM interrupted by user speech")
                        tts.interrupt()
                        break
                    
                    try:
                        content = chunk['message']['content']
                        print(content, end="", flush=True)
                        assistant_response += content
                        chunk_count += 1
                        
                        # NEW: Process with sentence splitter or fallback
                        if sentence_splitter:
                            # Use deep-eos sentence splitter
                            for sentence in sentence_splitter.add_chunk(content):
                                if sentence:
                                    sentence_preview = sentence[:50] + "..." if len(sentence) > 50 else sentence
                                    logger.debug(f"→ TTS [sentence]: '{sentence_preview}'")
                                    tts.add_word(sentence)
                        else:
                            # Use fallback WordAccumulator
                            phrases = word_acc.add_token(content)
                            for phrase in phrases:
                                if phrase:
                                    phrase_preview = phrase[:50] + "..." if len(phrase) > 50 else phrase
                                    logger.debug(f"→ TTS [phrase]: '{phrase_preview}'")
                                    tts.add_word(phrase)
                        
                    except KeyError as e:
                        logger.warning(f"Malformed chunk: {e}")
                        continue
                    except Exception as e:
                        logger.warning(f"Error processing chunk {chunk_count}: {e}")
                        continue
                
                llm_duration = time.time() - llm_start
                print(f"\n[LLM finished in {llm_duration:.2f}s]")
                
                # Flush remaining content
                with state_lock:
                    should_stop = should_stop_llm
                
                if not should_stop:
                    if sentence_splitter:
                        remaining = sentence_splitter.flush()
                    else:
                        remaining = word_acc.flush()
                    
                    if remaining:
                        logger.info(f"→ TTS (final flush): '{remaining}'")
                        tts.add_word(remaining)
                        print(f"[Queue after flush: {tts.word_queue.qsize()} items]")
                
                # Record metrics
                if chunk_count > 0:
                    metrics.record_time('avg_llm_response_time', time.time() - llm_start)
                    metrics.increment('llm_calls')
                    metrics.record_time('avg_tts_generation_time', time.time() - tts_start)
                    metrics.increment('tts_calls')
                
                with state_lock:
                    was_interrupted = should_stop_llm
                
                if not was_interrupted and chunk_count > 0:
                    stop_start = time.time()
                    logger.debug(f"[Starting TTS stop at T+{stop_start - llm_start:.2f}s]")
                    
                    tts.stop_stream(wait=True)
                    
                    stop_duration = time.time() - stop_start
                    logger.debug(f"[TTS stop took {stop_duration:.2f}s]")
                    
                elif chunk_count == 0:
                    logger.warning("No response received from LLM")
                    tts.stop_stream(wait=False)

            except ConnectionError as e:
                logger.error(f"LLM Connection Error: {e}")
                print(f"\n❌ LLM Connection Error: {e}")
                if tts.is_streaming:
                    tts.interrupt()
                
            except Exception as e:
                metrics.increment('errors')
                logger.error(f"LLM Error: {e}", exc_info=True)
                if tts.is_streaming:
                    tts.interrupt()
                
            finally:
                try:
                    with state_lock:
                        was_interrupted = should_stop_llm
                    
                    if was_interrupted:
                        tts.interrupt()
                    else:
                        if tts.is_streaming:
                            logger.warning("TTS still streaming after stop, forcing...")
                            tts.stop_stream(wait=True)
                        
                        sd.wait()
                    
                    # CUDA cleanup
                    if tts.device == 'cuda':
                        try:
                            import torch
                            torch.cuda.empty_cache()
                        except Exception as e:
                            pass
                        
                except Exception as e:
                    logger.error(f"TTS cleanup error: {e}")
                
                # Reset flags
                with state_lock:
                    llm_stream_active = False
                    should_stop_llm = False
                
                # Add to history
                if assistant_response and not was_interrupted:
                    try:
                        if hasattr(llm, 'add_to_history'):
                            llm.add_to_history("user", user_message)
                            llm.add_to_history("assistant", assistant_response)
                            print(f"\n{llm.get_history_summary()}")
                        else:
                            logger.warning("LLM missing add_to_history, reinitializing...")
                            llm = LLM(model=config.LLM_MODEL, host=config.LLM_HOST, max_retries=config.LLM_MAX_RETRIES)
                            llm.warmup()
                            llm.add_to_history("user", user_message)
                            llm.add_to_history("assistant", assistant_response)
                            print(f"\n{llm.get_history_summary()}")
                    except Exception as e:
                        logger.warning(f"Could not add to history: {e}")
                
                # Clear session
                with state_lock:
                    if not speech_detected:
                        session_context.clear()
                        logger.info("Ready for next input...")

        last_ready_state = ready_to_send
        sd.sleep(100)
        
except KeyboardInterrupt:
    logger.info("\n" + "="*60)
    logger.info("SHUTDOWN REQUESTED")
    logger.info("="*60)
    
    # Cleanup audio resources
    logger.info("Cleaning up audio resources...")
    if noise_reducer:
        noise_reducer.stop()
    audio_manager.stop_stream()
    
    # Log final buffer stats
    final_stats = audio_buffer_manager.get_stats()
    logger.info(f"Final buffer stats: {final_stats}")
    
    # Log final metrics
    metrics.log_summary()
    final_metrics = metrics.get_metrics()
    logger.info(f"Final metrics: {final_metrics}")
    
    # Stop health checker
    health_checker.stop()
    
    logger.info("CONVERSATION SUMMARY")
    logger.info("="*60)
    logger.info(llm.get_history_summary())
    
    logger.info("\nFull conversation:")
    for msg in llm.conversation_history:
        role = "User" if msg['role'] == 'user' else "Assistant"
        logger.info(f"\n{role}: {msg['content']}")
    
    logger.info("\nStopping...")
    transcription_queue.put(None)
    transcription_thread.join(timeout=2)
    logger.info("Stopped.")