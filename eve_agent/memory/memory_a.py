# eve_agent/memory/memory_a.py

from collections import deque
import time
from typing import Optional
import numpy as np


class MemoryA:
    """
    Memory A = Working Memory / Attention Gate

    - Short-term, volatile, contextual
    - Feeds the tunnel to Memory B
    - Salience based on content, emotion, questions, recency, and optional embeddings
    """

    def __init__(self, max_items: int = 7):
        self.max_items = max_items
        self.buffer = deque(maxlen=max_items)

    # -------------------------
    # Core operations
    # -------------------------

    def add(
        self,
        content: str,
        emotion: Optional[str] = None,
        tags: Optional[list[str]] = None,
        embedding: Optional[np.ndarray] = None,
    ):
        """
        Add a new conscious item to working memory.
        """
        item = {
            "content": content,
            "emotion": emotion,
            "timestamp": time.time(),
            "salience": self._estimate_salience(content, emotion),
            "tags": tags or [],
            "embedding": embedding,
        }
        self.buffer.append(item)

    def get_active(self, top_k: Optional[int] = None) -> list[str]:
        """
        Return active conscious context, sorted by salience + recency.
        """
        sorted_items = sorted(
            self.buffer,
            key=lambda x: (x["salience"], x["timestamp"]),
            reverse=True,
        )
        contents = [item["content"] for item in sorted_items]
        if top_k:
            return contents[:top_k]
        return contents

    def raw(self) -> list[dict]:
        """
        Full internal state (used by tunnel / diagnostics).
        """
        return list(self.buffer)

    def clear(self):
        """
        Clears working memory (sleep, reset, overload).
        """
        self.buffer.clear()

    def decay_salience(self, factor: float = 0.95):
        """
        Apply decay to all items to simulate fading attention over time.
        """
        for item in self.buffer:
            item["salience"] *= factor

    # -------------------------
    # Internal heuristics
    # -------------------------

    def _estimate_salience(self, content: str, emotion: Optional[str]) -> float:
        """
        Heuristic for attention weight.
        - Length boosts complex thoughts
        - Emotion influences urgency
        - Questions grab attention
        - Optional scaling for future embeddings
        """

        score = 0.0

        # Length heuristic (complex thoughts linger)
        score += min(len(content) / 100, 1.0)

        # Emotion boosts salience
        if emotion:
            emotion_boosts = {
                "happy": 0.3,
                "curious": 0.4,
                "concerned": 0.5,
                "neutral": 0.1,
            }
            score += emotion_boosts.get(emotion.lower(), 0.2)

        # Question = attention grabber
        if "?" in content:
            score += 0.3

        # Cap salience to reasonable range
        return min(score, 1.5)


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    mem_a = MemoryA(max_items=7)

    mem_a.add("User asking about agents", emotion="curious")
    mem_a.add("User is building Eve", emotion="happy", tags=["project"])
    mem_a.add("Does Eve understand context?", emotion="concerned")

    print("Active memory:", mem_a.get_active())
    print("Raw memory:", mem_a.raw())

    # Apply decay to simulate cognitive cycles
    mem_a.decay_salience()
    print("After decay:", mem_a.get_active())