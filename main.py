import sounddevice as sd
import numpy as np
from fft import NoiseReducer
from stt import STT
import queue
import threading

IN_RATE = 16000
CHUNK = 1024
CHANNELS = 1
BUFFER_DURATION = 3  # seconds of audio to accumulate before transcription

# VAD parameters
ENERGY_THRESHOLD = 0.01  # RMS energy threshold for speech detection
MIN_SPEECH_DURATION = 0.5  # Minimum seconds of speech before transcribing
SILENCE_DURATION = 1.0  # Seconds of silence to end speech segment

# Initialize components once
noise_reducer = NoiseReducer(input_rate=IN_RATE)
stt = STT(model="small", device="cuda", compute_type="float32")

# Buffer for accumulating audio
audio_buffer = []
speech_detected = False
silence_counter = 0
speech_counter = 0
buffer_lock = threading.Lock()
transcription_queue = queue.Queue()


def calculate_rms(audio):
    """Calculate RMS energy of audio signal"""
    return np.sqrt(np.mean(audio**2))


def is_speech(audio, threshold=ENERGY_THRESHOLD):
    """Simple energy-based voice activity detection"""
    rms = calculate_rms(audio)
    return rms > threshold


def transcription_worker():
    """Background thread for transcription"""
    while True:
        try:
            audio_data = transcription_queue.get()
            if audio_data is None:  # Poison pill to stop thread
                break
            
            # Final check: ensure audio has sufficient energy
            if calculate_rms(audio_data) > ENERGY_THRESHOLD:
                print("\n🎯 Transcribing speech segment...")
                # Transcribe the audio segment
                segments = stt.transcribe(audio_data)
                
                has_content = False
                for segment in segments:
                    # Filter out very short or likely spurious segments
                    if len(segment.text.strip()) > 1 and segment.text.strip().lower() not in ['you', 'thank you.']:
                        print(f"📝 [{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
                        has_content = True
                
                if not has_content:
                    print("⚠️ No meaningful speech detected in segment")
            else:
                print("⚠️ Skipped low-energy segment")
                
        except Exception as e:
            print(f"❌ Transcription error: {e}")


# Start transcription worker thread
transcription_thread = threading.Thread(target=transcription_worker, daemon=True)
transcription_thread.start()


def on_enhanced_audio(audio):
    """Callback for enhanced audio output with VAD"""
    global audio_buffer, speech_detected, silence_counter, speech_counter
    
    # Check if this chunk contains speech
    has_speech = is_speech(audio)
    
    with buffer_lock:
        if has_speech:
            speech_counter += len(audio) / IN_RATE
            silence_counter = 0
            
            # Start recording speech
            if not speech_detected:
                speech_detected = True
                print("\n🎤 Speech detected, recording...")
            
            audio_buffer.append(audio)
            
        elif speech_detected:
            # We're in a speech segment but current chunk is silent
            silence_counter += len(audio) / IN_RATE
            audio_buffer.append(audio)
            
            # If silence exceeds threshold, end the speech segment
            if silence_counter >= SILENCE_DURATION:
                # Check if we have enough speech
                if speech_counter >= MIN_SPEECH_DURATION:
                    print(f"✅ Speech segment ended ({speech_counter:.1f}s)")
                    
                    # Concatenate and send for transcription
                    full_audio = np.concatenate(audio_buffer)
                    try:
                        transcription_queue.put_nowait(full_audio)
                    except queue.Full:
                        print("⚠️ Transcription queue full, skipping segment")
                else:
                    print(f"⚠️ Speech too short ({speech_counter:.1f}s), discarding")
                
                # Reset state
                audio_buffer = []
                speech_detected = False
                speech_counter = 0
                silence_counter = 0
        
        # Safeguard: if buffer gets too large, process it anyway
        total_samples = sum(len(chunk) for chunk in audio_buffer)
        duration = total_samples / IN_RATE
        if duration >= 15:  # Max 15 seconds per segment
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


# Set the callback
noise_reducer.set_output_callback(on_enhanced_audio)


# Audio input callback
def audio_callback(indata, frames, time, status):
    if status:
        print("Status:", status)
    
    # Send audio to noise reducer
    noise_reducer.process_audio(indata[:, 0])


# Start noise reduction and audio stream
print("🎤 Initializing real-time transcription system with VAD...")
print(f"🔊 Energy threshold: {ENERGY_THRESHOLD}")
print(f"⏱️  Min speech duration: {MIN_SPEECH_DURATION}s")
print(f"🤫 Silence duration to end segment: {SILENCE_DURATION}s\n")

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
            while True:
                sd.sleep(100)
        except KeyboardInterrupt:
            print("\n🛑 Stopping...")
            transcription_queue.put(None)  # Signal transcription thread to stop
            transcription_thread.join(timeout=2)
            print("✅ Stopped.")