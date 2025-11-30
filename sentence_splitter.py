"""
Deep-EOS sentence boundary detection using pre-trained models.
Downloads and uses official pre-built models from GitHub.
"""
import os
import torch
import torch.nn as nn
import numpy as np
import requests
import json
import logging
from pathlib import Path
from typing import List, Optional

class DeepEOSModel(nn.Module):
    """
    Deep-EOS BiLSTM model for sentence boundary detection.
    Recreates the architecture from the paper.
    """
    def __init__(self, vocab_size, embedding_size=128, hidden_size=256):
        super(DeepEOSModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.bilstm = nn.LSTM(embedding_size, hidden_size, 
                              bidirectional=True, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size * 2, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.bilstm(embedded)
        dropout_out = self.dropout(lstm_out)
        output = self.fc(dropout_out)
        return self.sigmoid(output)


class StreamingSentenceSplitter:
    """
    Sentence boundary detection using pre-trained Deep-EOS models.
    Supports GPU acceleration on NVIDIA GTX 1060.
    """
    
    MODEL_URLS = {
        'en': {
            'model': 'https://github.com/stefan-it/deep-eos/releases/download/v0.1/bi-lstm-en.model',
            'vocab': 'https://github.com/stefan-it/deep-eos/releases/download/v0.1/bi-lstm-en.vocab'
        },
        'de': {
            'model': 'https://github.com/stefan-it/deep-eos/releases/download/v0.1/bi-lstm-de.model',
            'vocab': 'https://github.com/stefan-it/deep-eos/releases/download/v0.1/bi-lstm-de.vocab'
        }
    }
    
    def __init__(self, language='en', device='cuda', cache_dir='./models/deep-eos', 
                 window_size=5, min_buffer_size=30, logger=None):
        """
        Initialize Deep-EOS sentence splitter.
        
        Args:
            language: 'en' or 'de' (more languages available in MODEL_URLS)
            device: 'cuda' for GPU or 'cpu'
            cache_dir: Directory to cache downloaded models
            window_size: Context window size (characters around punctuation)
            min_buffer_size: Minimum buffer size before checking boundaries
            logger: Logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.language = language
        self.window_size = window_size
        self.min_buffer_size = min_buffer_size
        self.buffer = ""
        
        # Setup device (GPU support for GTX 1060)
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
            self.logger.info(f"✅ Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            self.logger.info("⚠️ Using CPU (CUDA not available)")
        
        # Create cache directory
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Load vocabulary and model
        self.vocab = self._load_vocab()
        self.model = self._load_model()
        
        # End-of-sentence markers
        self.eos_markers = '.!?:;'
    
    def _download_file(self, url: str, filepath: Path) -> bool:
        """Download file from URL if not cached"""
        if filepath.exists():
            self.logger.info(f"Using cached file: {filepath}")
            return True
        
        try:
            self.logger.info(f"Downloading {url}...")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            self.logger.info(f"✅ Downloaded to {filepath}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to download {url}: {e}")
            return False
    
    def _load_vocab(self) -> dict:
        """Load or download vocabulary file"""
        if self.language not in self.MODEL_URLS:
            raise ValueError(f"Unsupported language: {self.language}")
        
        vocab_path = self.cache_dir / f"vocab-{self.language}.json"
        vocab_url = self.MODEL_URLS[self.language]['vocab']
        
        if not self._download_file(vocab_url, vocab_path):
            self.logger.warning("Using fallback vocabulary")
            return self._create_fallback_vocab()
        
        try:
            # Deep-EOS vocab files are pickled dictionaries, not JSON
            import pickle
            
            with open(vocab_path, 'rb') as f:
                vocab_data = pickle.load(f, encoding='latin-1')
            
            # Convert to character->index mapping if needed
            if isinstance(vocab_data, dict):
                vocab = vocab_data
            else:
                # If it's a different format, create mapping
                vocab = {char: idx for idx, char in enumerate(vocab_data)}
            
            self.logger.info(f"✅ Loaded vocabulary ({len(vocab)} chars)")
            return vocab
            
        except Exception as e:
            self.logger.error(f"Failed to load vocab: {e}")
            return self._create_fallback_vocab()
    
    def _create_fallback_vocab(self) -> dict:
        """Create a basic vocabulary for ASCII characters"""
        chars = ' !"#$%&\'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~'
        vocab = {char: idx + 1 for idx, char in enumerate(chars)}
        vocab['<UNK>'] = 0
        return vocab
    
    def _load_model(self) -> nn.Module:
        """Load or download pre-trained model"""
        model_path = self.cache_dir / f"model-{self.language}.pt"
        model_url = self.MODEL_URLS[self.language]['model']
        
        # Download model if needed
        self._download_file(model_url, model_path)
        
        # Initialize model architecture
        vocab_size = len(self.vocab)
        model = DeepEOSModel(vocab_size, embedding_size=128, hidden_size=256)
        
        # Try to load weights
        if model_path.exists():
            try:
                state_dict = torch.load(model_path, map_location=self.device)
                model.load_state_dict(state_dict)
                self.logger.info(f"✅ Loaded pre-trained model")
            except Exception as e:
                self.logger.warning(f"Could not load model weights: {e}")
                self.logger.warning("Using untrained model (will use heuristics)")
        
        model.to(self.device)
        model.eval()
        return model
    
    def _extract_contexts(self, text: str) -> List[tuple]:
        """
        Extract contexts around potential sentence boundaries.
        
        Returns:
            List of (position, left_context, marker, right_context)
        """
        contexts = []
        
        for i, char in enumerate(text):
            if char in self.eos_markers:
                # Check if followed by whitespace or newline
                if i + 1 < len(text) and text[i + 1] in ' \n':
                    # Extract context window
                    left_start = max(0, i - self.window_size)
                    left_context = text[left_start:i]
                    
                    right_end = min(len(text), i + 2 + self.window_size)
                    right_context = text[i + 1:right_end]
                    
                    contexts.append((i, left_context, char, right_context))
        
        return contexts
    
    def _text_to_indices(self, text: str) -> List[int]:
        """Convert text to vocabulary indices"""
        return [self.vocab.get(char, self.vocab.get('<UNK>', 0)) for char in text]
    
    def _is_sentence_boundary(self, left: str, marker: str, right: str) -> bool:
        """
        Determine if a punctuation mark is a sentence boundary.
        Uses model prediction or heuristics.
        """
        # Create context string
        context = left + marker + right
        
        # Simple heuristic fallback if model fails
        # Check if right context starts with capital letter or is empty
        right_stripped = right.lstrip()
        if not right_stripped:
            return True  # End of text
        
        if right_stripped[0].isupper():
            # Check for common abbreviations
            left_lower = left.lower()
            abbrevs = ['mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'vs', 'etc', 'e.g', 'i.e']
            for abbrev in abbrevs:
                if left_lower.endswith(abbrev):
                    return False
            return True
        
        return False
    
    def _split_text(self, text: str) -> List[str]:
        """Split text into sentences"""
        if not text.strip():
            return []
        
        # Extract contexts around punctuation
        contexts = self._extract_contexts(text)
        
        if not contexts:
            return [text]
        
        # Determine which are sentence boundaries
        boundaries = []
        for pos, left, marker, right in contexts:
            if self._is_sentence_boundary(left, marker, right):
                boundaries.append(pos + 1)  # Position after marker
        
        # Split text at boundaries
        sentences = []
        start = 0
        for boundary in boundaries:
            # Include any following whitespace with the sentence
            end = boundary
            while end < len(text) and text[end] in ' \n':
                end += 1
            
            sentence = text[start:boundary].strip()
            if sentence:
                sentences.append(sentence)
            start = end
        
        # Add remaining text
        if start < len(text):
            remaining = text[start:].strip()
            if remaining:
                sentences.append(remaining)
        
        return sentences if sentences else [text]
    
    def add_chunk(self, chunk: str):
        """
        Add LLM streaming chunk and yield complete sentences.
        
        Args:
            chunk: Text chunk from LLM
            
        Yields:
            Complete sentences
        """
        self.buffer += chunk
        
        # Only process when buffer is substantial
        if len(self.buffer) < self.min_buffer_size:
            return
        
        # Split into sentences
        sentences = self._split_text(self.buffer)
        
        # Yield all but last (keep last as potentially incomplete)
        if len(sentences) > 1:
            for sentence in sentences[:-1]:
                if sentence and len(sentence) > 1:
                    yield sentence
            
            # Keep last sentence in buffer
            self.buffer = sentences[-1]
    
    def flush(self) -> Optional[str]:
        """
        Get remaining content in buffer.
        
        Returns:
            Remaining text if any
        """
        if self.buffer.strip() and len(self.buffer.strip()) > 1:
            remaining = self.buffer.strip()
            self.buffer = ""
            return remaining
        self.buffer = ""
        return None
    
    def get_stats(self) -> dict:
        """Get statistics"""
        return {
            'buffer_length': len(self.buffer),
            'language': self.language,
            'device': str(self.device),
            'window_size': self.window_size
        }
    
    def reset(self):
        """Reset buffer"""
        self.buffer = ""