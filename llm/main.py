from ollama import Client

class LLM:
    def __init__(self, model="llama3.2:1b", host="http://localhost:11434"):
        self.model_name = model
        self.client = Client(host=host)
        self.conversation_history = []
        
        # Voice assistant system prompt
        self.system_prompt = """You are a helpful voice assistant. Keep responses:
- Brief (1-2 sentences maximum)
- Conversational and natural
- Direct and to the point
- Friendly but concise

Remember the conversation context and refer back to it naturally."""

    def stream_generate(self, user_message, use_history=True):
        """
        Stream generate response with optional conversation history
        
        Args:
            user_message: The user's input text
            use_history: Whether to include conversation history (default: True)
        """
        # Build messages list
        messages = [{"role": "system", "content": self.system_prompt}]
        
        if use_history and self.conversation_history:
            # Add conversation history (last 6 messages = 3 exchanges)
            messages.extend(self.conversation_history[-6:])
        
        # Add current user message
        messages.append({"role": "user", "content": user_message})
        
        # Stream the response
        stream = self.client.chat(
            model=self.model_name,
            messages=messages,
            stream=True,
        )

        return stream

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
        self.client.chat(
            model=self.model_name, 
            messages=[{"role": "user", "content": "Warming you up!"}]
        )
        print("✅ Ollama model is ready!")