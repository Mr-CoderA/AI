import sounddevice as sd
import numpy as np
from fft import NoiseReducer
from stt import STT
import queue
import threading
from llm import LLM

IN_RATE = 16000
CHUNK = 1024
CHANNELS = 1
BUFFER_DURATION = 3  # seconds of audio to accumulate before transcription

# VAD parameters
ENERGY_THRESHOLD = 0.01
MIN_SPEECH_DURATION = 0.3  # Changed from 0.5
SILENCE_DURATION = 1.2      # Changed from 1.0
SHORT_PAUSE_DURATION = 0.5  # New - ignore brief pauses

# Initialize components once
noise_reducer = NoiseReducer(input_rate=IN_RATE)
stt = STT(model="small", device="cuda", compute_type="float32")
llm = LLM()  # Create instance
llm.warmup()
# Buffer for accumulating audio
audio_buffer = []
speech_detected = False
silence_counter = 0
continuous_silence_counter = 0  # NEW - tracks uninterrupted silence
speech_counter = 0
last_chunk_had_speech = False 
buffer_lock = threading.Lock()
transcription_queue = queue.Queue()
complete_context = []
session_context = []
is_transcribing = False
llm_stream_active = False
should_stop_llm = False

def calculate_rms(audio):
    """Calculate RMS energy of audio signal"""
    return np.sqrt(np.mean(audio**2))


def is_speech(audio, threshold=ENERGY_THRESHOLD):
    """Simple energy-based voice activity detection"""
    rms = calculate_rms(audio)
    return rms > threshold

flag_lock = threading.Lock()

def transcription_worker():
    global complete_context, is_transcribing, session_context
    
    while True:
        try:
            audio_data = transcription_queue.get()
            if audio_data is None:
                break
            
            if calculate_rms(audio_data) > ENERGY_THRESHOLD:
                print("\n🎯 Transcribing speech segment...")
                
                with flag_lock:
                    is_transcribing = True
                
                segments = stt.transcribe(audio_data)
                
                has_content = False
                for segment in segments:
                    if len(segment.text.strip()) > 1 and segment.text.strip().lower() not in ['you', 'thank you.']:
                        print(f"📝 [{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
                        complete_context.append(segment.text)
                        session_context.append(segment.text)
                        has_content = True
                
                with flag_lock:
                    is_transcribing = False
                
                if not has_content:
                    print("⚠️ No meaningful speech detected in segment")
            else:
                print("⚠️ Skipped low-energy segment")
                
        except Exception as e:
            print(f"❌ Transcription error: {e}")
            with flag_lock:
                is_transcribing = False


# Start transcription worker thread
transcription_thread = threading.Thread(target=transcription_worker, daemon=True)
transcription_thread.start()

def on_enhanced_audio(audio):
    """Callback for enhanced audio output with VAD"""
    global audio_buffer, speech_detected,is_transcribing, silence_counter, speech_counter
    global continuous_silence_counter, last_chunk_had_speech
    global session_context, llm_stream_active, should_stop_llm  # ADD THESE

    has_speech = is_speech(audio)
    chunk_duration = len(audio) / IN_RATE
    
    with buffer_lock:
        if has_speech:
            speech_counter += chunk_duration
            silence_counter = 0
            
            continuous_silence_counter = 0
            last_chunk_had_speech = True
            
            # ✅ INTERRUPT LLM IF IT'S SPEAKING
            if llm_stream_active and not is_transcribing:
                print("\n\n⚠️ Speech detected - interrupting LLM...")
                should_stop_llm = True
            
            if not speech_detected:
                speech_detected = True
                session_context = []
                print("\n🎤 Speech detected, recording...")
            
            audio_buffer.append(audio)
            
        elif speech_detected:
            # We're in a speech segment but current chunk is silent
            silence_counter += chunk_duration
            
            # NEW - Only increment continuous silence if last chunk was also silent
            if not last_chunk_had_speech:
                continuous_silence_counter += chunk_duration
            else:
                continuous_silence_counter = chunk_duration  # Start counting
            
            last_chunk_had_speech = False  # NEW
            audio_buffer.append(audio)
            
            # NEW - Distinguish between short pause and end of speech
            if continuous_silence_counter < SHORT_PAUSE_DURATION:
                # Short pause, just keep recording
                pass
            elif continuous_silence_counter >= SILENCE_DURATION:
                # Long silence, end segment
                if speech_counter >= MIN_SPEECH_DURATION:
                    print(f"✅ Speech segment ended ({speech_counter:.1f}s)")
                    
                    full_audio = np.concatenate(audio_buffer)
                    try:
                        transcription_queue.put_nowait(full_audio)
                    except queue.Full:
                        print("⚠️ Transcription queue full, skipping segment")
                        
                else:
                    speech_detected = False
                    is_transcribing = False
                    
                    print(f"⚠️ Speech too short ({speech_counter:.1f}s), discarding")
                
                # Reset state
                audio_buffer = []
                speech_detected = False
                speech_counter = 0
                silence_counter = 0
                continuous_silence_counter = 0  # NEW
                last_chunk_had_speech = False   # NEW
        
        # Safeguard remains the same
        total_samples = sum(len(chunk) for chunk in audio_buffer)
        duration = total_samples / IN_RATE
        if duration >= 15:
            print(f"⚠️ Buffer limit reached ({duration:.1f}s), processing...")
            full_audio = np.concatenate(audio_buffer)
            try:
                transcription_queue.put_nowait(full_audio)
            except queue.Full:
                print("⚠️ Transcription queue full, skipping segment")
            
            audio_buffer = []
            speech_detected = False
            speech_counter = 0
            silence_counter = 0
            continuous_silence_counter = 0  # NEW
            last_chunk_had_speech = False   # NEW


# Set the callback
noise_reducer.set_output_callback(on_enhanced_audio)


# Audio input callback
def audio_callback(indata, frames, time, status):
    if status:
        print("Status:", status)
    
    # Send audio to noise reducer
    noise_reducer.process_audio(indata[:, 0])


if not is_transcribing and not speech_detected:
    print("------------ The model can send session to the llama ------------------")


# Start noise reduction and audio stream
print("🎤 Initializing real-time transcription system with VAD...")
print(f"🔊 Energy threshold: {ENERGY_THRESHOLD}")
print(f"⏱️  Min speech duration: {MIN_SPEECH_DURATION}s")
print(f"🤫 Silence duration to end segment: {SILENCE_DURATION}s\n")
print(f"⏸️  Short pause threshold: {SHORT_PAUSE_DURATION}s\n")

with noise_reducer:
    with sd.InputStream(
        samplerate=IN_RATE,
        blocksize=CHUNK,
        channels=CHANNELS,
        dtype='float32',
        callback=audio_callback
    ):
        print("✅ Real-time transcription active. Speak to begin!")
        print("Press Ctrl+C to stop.\n")

        try:
            last_ready_state = False
            while True:
                # Check if ready to send to LLM
                ready_to_send = (not is_transcribing and 
                                not speech_detected and 
                                len(session_context) > 0 and
                                not llm_stream_active)  # Don't start if already active
                
                if ready_to_send and not last_ready_state:
                    print("\n" + "="*60)
                    print("✅ Ready to send to LLM")
                    print(f"Session context: {session_context}")
                    print("="*60 + "\n")
                    
                    # ✅ RESET INTERRUPTION FLAG AND SET ACTIVE FLAG
                    should_stop_llm = False
                    llm_stream_active = True

                    user_message = " ".join(session_context).strip()

                    print(f"👤 You: {user_message}")
                    print("🤖 Assistant: ", end="")

                    assistant_response = ""

                    try:
                        stream = llm.stream_generate(user_message, use_history=True)  # ✅ Use instance with history
                        
                        for chunk in stream:
                            if should_stop_llm:
                                print("\n\n🛑 LLM interrupted by user speech")
                                break
                            
                            content = chunk['message']['content']
                            print(content, end="", flush=True)
                            assistant_response += content
                        # Only print newline if we completed normally
                        if not should_stop_llm:
                            print("\n")
                        
                    except Exception as e:
                        print(f"\n❌ LLM Error: {e}")
                        
                    finally:
                        llm_stream_active = False
                        should_stop_llm = False
                        
                        # ✅ Add to history (only complete exchanges)
                        if assistant_response and not should_stop_llm:
                            llm.add_to_history("user", user_message)
                            llm.add_to_history("assistant", assistant_response)
                            print(f"\n{llm.get_history_summary()}")
                        
                        # Clear current session
                        if not speech_detected:
                            session_context = []
                            print("\n🎤 Ready for next input...\n")

                last_ready_state = ready_to_send
                sd.sleep(100)
                
        except KeyboardInterrupt:
            print("\n" + "="*60)
            print("✅ CONVERSATION SUMMARY")
            print("="*60)
            print(llm.get_history_summary())
    
            print("\n📜 Full conversation:")
            for msg in llm.conversation_history:
                role = "👤 You" if msg['role'] == 'user' else "🤖 Assistant"
                print(f"\n{role}: {msg['content']}")
            
            print("\n🛑 Stopping...")
            transcription_queue.put(None)
            transcription_thread.join(timeout=2)
            print("✅ Stopped.")