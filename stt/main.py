from faster_whisper import WhisperModel


class STT:
    
    def __init__(self, model="small", device="cuda", compute_type="float32", language="en"):
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.default_language = language
        self.model = None
        
        # Try loading with specified settings
        print(f"🔄 Loading Whisper model '{model}' on {device}...")
        
        try:
            self.model = WhisperModel(model, device=device, compute_type=compute_type)
            print(f"✅ Whisper model loaded successfully on {device}")
            
        except Exception as e:
            print(f"❌ Failed to load on {device} with {compute_type}: {e}")
            
            # Fallback 1: Try CPU with same compute type
            if device == "cuda":
                print("🔄 Falling back to CPU...")
                try:
                    self.model = WhisperModel(model, device="cpu", compute_type=compute_type)
                    self.device = "cpu"
                    print(f"✅ Model loaded on CPU with {compute_type}")
                    return
                except Exception as e2:
                    print(f"❌ CPU fallback failed: {e2}")
            
            # Fallback 2: Try int8 on CPU (lightest option)
            if compute_type != "int8":
                print("🔄 Falling back to int8 on CPU...")
                try:
                    self.model = WhisperModel(model, device="cpu", compute_type="int8")
                    self.device = "cpu"
                    self.compute_type = "int8"
                    print(f"⚠️ Model loaded with reduced precision (int8 on CPU)")
                    return
                except Exception as e3:
                    print(f"❌ All fallbacks failed: {e3}")
            
            raise RuntimeError(f"Could not load Whisper model with any configuration. Last error: {e}")

    def transcribe(self, audio_data, beam_size=5, language=None, vad_filter=True, max_retries=3):
        if self.model is None:
            raise RuntimeError("Model not initialized. Cannot transcribe.")
        
        language = language or self.default_language
        
        for attempt in range(max_retries):
            try:
                segments, info = self.model.transcribe(
                    audio_data, 
                    beam_size=beam_size,
                    language=language,
                    vad_filter=vad_filter,
                    vad_parameters=dict(
                        threshold=0.5,
                        min_speech_duration_ms=250,
                        min_silence_duration_ms=500
                    ),
                    condition_on_previous_text=False,
                    compression_ratio_threshold=2.4,
                    log_prob_threshold=-1.0,
                    no_speech_threshold=0.6
                )
                
                if self.default_language is None or info.language_probability < 0.7:
                    print(f"🌍 Detected language: '{info.language}' "
                        f"(probability: {info.language_probability:.2f})")
                
                return segments
                
            except RuntimeError as e:
                if "CUDA" in str(e) or "out of memory" in str(e).lower():
                    print(f"⚠️ CUDA error on attempt {attempt + 1}/{max_retries}: {e}")
                    
                    if attempt < max_retries - 1:
                        # Try to recover CUDA
                        try:
                            import torch
                            torch.cuda.empty_cache()
                            print("🔄 Cleared CUDA cache, retrying...")
                            continue
                        except:
                            pass
                    
                    # If CUDA keeps failing, switch to CPU permanently
                    if self.device == "cuda":
                        print("⚠️ CUDA unreliable, switching to CPU permanently...")
                        try:
                            self.model = WhisperModel(
                                self.model_name, 
                                device="cpu", 
                                compute_type="int8"
                            )
                            self.device = "cpu"
                            self.compute_type = "int8"
                            print("✅ Switched to CPU mode")
                            continue
                        except Exception as cpu_error:
                            print(f"❌ CPU fallback failed: {cpu_error}")
                            raise
                else:
                    print(f"❌ Transcription error on attempt {attempt + 1}/{max_retries}: {e}")
                    if attempt < max_retries - 1:
                        import time
                        time.sleep(0.5)  # Brief delay before retry
                        continue
                    raise
            
            except Exception as e:
                print(f"❌ Unexpected error on attempt {attempt + 1}/{max_retries}: {e}")
                if attempt < max_retries - 1:
                    import time
                    time.sleep(0.5)
                    continue
                raise
        
        raise RuntimeError(f"Transcription failed after {max_retries} attempts")