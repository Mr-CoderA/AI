from faster_whisper import WhisperModel


class STT:
    
    def __init__(self, model="small", device="cuda", compute_type="float32", language="en"):
        """
        Initialize the STT model once
        
        Args:
            model: Model size (tiny, base, small, medium, large)
            device: Device to run on (cuda, cpu)
            compute_type: Computation type (float16, float32, int8)
            language: Default language (en, None for auto-detection)
        """
        self.model_name = model
        self.device = device
        self.compute_type = compute_type
        self.default_language = language
        
        # Initialize the model once during instantiation
        print(f"🔄 Loading Whisper model '{model}' on {device}...")
        self.model = WhisperModel(
            model, 
            device=device, 
            compute_type=compute_type
        )
        print(f"✅ Whisper model loaded successfully")

    def transcribe(self, audio_data, beam_size=5, language=None, vad_filter=True):
        """
        Transcribe audio data
        
        Args:
            audio_data: numpy array of audio samples (float32)
            beam_size: Beam size for decoding
            language: Language code (None for auto-detection)
            vad_filter: Enable VAD filtering in Whisper
        
        Returns:
            segments: Iterator of transcription segments
        """
        # Use default language if not specified
        if language is None:
            language = self.default_language
        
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
            condition_on_previous_text=False,  # Prevent hallucination
            compression_ratio_threshold=2.4,  # Filter out low quality segments
            log_prob_threshold=-1.0,  # Filter out uncertain segments
            no_speech_threshold=0.6  # Higher threshold to reduce false positives
        )
        
        # Only show language detection if auto-detecting or low confidence
        if self.default_language is None or info.language_probability < 0.7:
            print(f"🌍 Detected language: '{info.language}' "
                  f"(probability: {info.language_probability:.2f})")
        
        return segments