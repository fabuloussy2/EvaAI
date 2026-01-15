# eve_agent/llm/interface.py

import requests
import json
import re
import random
from typing import Dict, Generator, Optional

class LLMModule:
    """
    Unified LLM interface using Ollama HTTP API.
    Supports streaming, memory injection, critique, and agentic prompts.
    """

    def __init__(
        self, 
        model_name="mistral:latest", 
        crit_model="llama3.2:latest", # Updated to Llama 3.2
        api_url="http://127.0.0.1:11434/api/generate"
    ):
        self.model_name = model_name
        self.crit_model = crit_model
        self.url = api_url

    # -------------------------
    # Core Streaming Logic
    # -------------------------
    def send_prompt_stream(self, model: str, prompt: str, chunk_size: int = 20) -> Generator[str, None, None]:
        payload = {"model": model, "prompt": prompt, "stream": True}
        try:
            # Increased timeout to 120s to handle dual-model load on local hardware
            response = requests.post(self.url, json=payload, stream=True, timeout=120)
            buffer = ""
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    body = json.loads(line)
                    chunk = body.get("response", "")
                    buffer += chunk
                    
                    while len(buffer) >= chunk_size:
                        yield buffer[:chunk_size]
                        buffer = buffer[chunk_size:]
                        
                    if body.get("done"):
                        if buffer:
                            yield buffer
                        break
                except json.JSONDecodeError:
                    continue
        except Exception as e:
            # This is exactly what Eve saw when she felt "frustrated"
            yield f"[LLM ERROR] {str(e)}"

    def generate_response(self, prompt: str, chunk_size: int = 20) -> Generator[str, None, None]:
        for chunk in self.send_prompt_stream(self.model_name, prompt, chunk_size):
            yield chunk

    # -------------------------
    # Structured VAI Critique
    # -------------------------
    def generate_critique(self, prompt: str) -> Dict[str, int]:
        """
        Parses V (Validity), A (Affect), I (Identity) from the critic model.
        """
        full_text = ""
        try:
            # Uses the faster Llama 3.2 model now
            for chunk in self.send_prompt_stream(self.crit_model, prompt, chunk_size=50):
                full_text += chunk
            
            # Improved extraction for V:X format
            digits = [int(d) for d in re.findall(r'[VAI]:(\d)', full_text)]
            if len(digits) == 3:
                return {"V": digits[0], "A": digits[1], "I": digits[2]}
        except Exception:
            pass
            
        return {"V": 3, "A": 3, "I": 3} # Neutral fallback

    # ... (rest of the generate_agentic method stays the same)