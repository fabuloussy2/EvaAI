# eve_agent/affect/emotion.py

from transformers import pipeline
from collections import deque
import numpy as np

class EmotionEngine:
    """
    Short-term emotion engine with decay and memory influence.
    Provides numeric and qualitative emotional state for Eve's cognition.
    """
    
    def __init__(self, decay_rate: float = 0.05, history_size: int = 10):
        # HuggingFace sentiment-analysis pipeline
        self.sentiment_pipe = pipeline("sentiment-analysis")
        
        # Short-term numeric state (-1 to 1)
        self.state_value = 0.0
        
        # Qualitative state
        self.current_state = "neutral"
        
        # Recent history (weighted)
        self.history = deque(maxlen=history_size)
        
        # Decay toward neutral if no input
        self.decay_rate = decay_rate

    # -------------------------
    # Map sentiment to numeric value
    # -------------------------
    def sentiment_to_value(self, sentiment: str) -> float:
        mapping = {
            "POSITIVE": 1.0,
            "NEUTRAL": 0.0,
            "NEGATIVE": -1.0
        }
        return mapping.get(sentiment.upper(), 0.0)

    # -------------------------
    # Update emotion from text input
    # -------------------------
    def modulate(self, input_text: str) -> str:
        # Sentiment prediction
        result = self.sentiment_pipe(input_text)[0]
        sentiment = result["label"]
        value = self.sentiment_to_value(sentiment)
        
        # Append weighted by recency
        self.history.append(value)
        
        # Weighted average (more recent events matter more)
        weights = np.linspace(0.5, 1.0, num=len(self.history))
        avg_value = np.average(np.array(self.history), weights=weights)
        
        # Decay toward neutral
        self.state_value += (avg_value - self.state_value) * (1 - self.decay_rate)
        
        # Update qualitative state
        self.current_state = self._qualitative_state(self.state_value)
        
        return self.current_state

    # -------------------------
    # Qualitative mapping
    # -------------------------
    def _qualitative_state(self, value: float) -> str:
        if value > 0.7:
            return "excited"
        elif value > 0.3:
            return "curious"
        elif value > 0.1:
            return "calm"
        elif value < -0.7:
            return "frustrated"
        elif value < -0.3:
            return "concerned"
        elif value < -0.1:
            return "anxious"
        else:
            return "neutral"

    # -------------------------
    # Numeric influence
    # -------------------------
    def get_value(self) -> float:
        return self.state_value

    # -------------------------
    # Influence string for prompts
    # -------------------------
    def get_influence(self) -> str:
        return f"{self.current_state} ({self.state_value:.2f})"


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    emotion_engine = EmotionEngine()
    
    texts = [
        "I'm excited to learn about AI!",
        "This is confusing and frustrating.",
        "I feel okay about the progress."
    ]
    
    for t in texts:
        state = emotion_engine.modulate(t)
        print(f"Input: {t} -> Emotional state: {state} | Influence: {emotion_engine.get_influence()} | Value: {emotion_engine.get_value():.2f}")