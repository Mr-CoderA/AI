from ollama import Client
import time

class LLM:
    def __init__(self, model="llama3.2:1b", host="http://localhost:11434", max_retries=3):
        self.model_name = model
        self.host = host
        self.max_retries = max_retries
        self.client = None
        self.conversation_history = []  # ← Make sure this line exists
        
        self.system_prompt = """You are a helpful voice assistant. Keep responses:
- Brief (1-2 sentences maximum)
- Conversational and natural
- Direct and to the point
- Friendly but concise

Remember the conversation context and refer back to it naturally."""
        
        self._init_client()
    
    def _init_client(self):
        """Initialize Ollama client with retry logic"""
        for attempt in range(self.max_retries):
            try:
                self.client = Client(host=self.host)
                self.client.list()
                print(f"✅ Connected to Ollama at {self.host}")
                return
            except Exception as e:
                print(f"⚠️ Connection attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise ConnectionError(f"Could not connect to Ollama after {self.max_retries} attempts")

    def stream_generate(self, user_message, use_history=True):
        messages = [{"role": "system", "content": self.system_prompt}]
        
        if use_history and self.conversation_history:
            messages.extend(self.conversation_history[-6:])
        
        messages.append({"role": "user", "content": user_message})
        
        for attempt in range(self.max_retries):
            try:
                stream = self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    stream=True,
                )
                return stream
                
            except ConnectionError as e:
                print(f"⚠️ Connection error on attempt {attempt + 1}/{self.max_retries}: {e}")
                if attempt < self.max_retries - 1:
                    print("🔄 Reinitializing client...")
                    self._init_client()
                    time.sleep(1)
                else:
                    raise
                    
            except Exception as e:
                print(f"❌ LLM error on attempt {attempt + 1}/{self.max_retries}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(1)
                else:
                    raise

    # ✅ ADD THESE METHODS - They're missing from your file!
    def add_to_history(self, role, content):
        """Add a message to conversation history"""
        if content.strip():  # Only add non-empty messages
            self.conversation_history.append({
                "role": role,
                "content": content.strip()
            })
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
        print("🗑️ Conversation history cleared")
    
    def get_history_summary(self):
        """Get a summary of conversation history"""
        return f"📚 History: {len(self.conversation_history)} messages"

    def warmup(self):
        print(f"🔄 Loading Ollama model '{self.model_name}'...")
        
        for attempt in range(self.max_retries):
            try:
                self.client.chat(
                    model=self.model_name, 
                    messages=[{"role": "user", "content": "Warming you up!"}]
                )
                print("✅ Ollama model is ready!")
                return
            except Exception as e:
                print(f"⚠️ Warmup attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(2)
                else:
                    print("❌ Warmup failed, but continuing (model will load on first use)")