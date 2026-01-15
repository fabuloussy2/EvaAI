# eve_agent/memory/memory_siphon.py

import time
import numpy as np
from typing import Optional
from sentence_transformers import SentenceTransformer
from eve_agent.memory.memory_a import MemoryA
from eve_agent.memory.memory_b import MemoryB


class MemorySiphon:
    """
    Transfers fading items from MemoryA (working memory / attention gate)
    into MemoryB (long-term memory) with embeddings and metadata.

    This creates the "Dreaming" / Cleanup cycle.
    """

    def __init__(
        self,
        memory_a: MemoryA,
        memory_b: MemoryB,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        decay_threshold: float = 0.3,
        max_push_per_cycle: int = 3,
    ):
        self.memory_a = memory_a
        self.memory_b = memory_b
        self.decay_threshold = decay_threshold
        self.max_push_per_cycle = max_push_per_cycle

        # Load embedding model
        self.embedder = SentenceTransformer(embedding_model_name)

    # -------------------------
    # Core siphon operation
    # -------------------------
    def siphon(self):
        """
        Detect low-salience items and push them into MemoryB.
        """
        buffer = self.memory_a.raw()
        if not buffer:
            return []

        # Sort by salience ascending (lowest first)
        sorted_items = sorted(buffer, key=lambda x: x["salience"])

        pushed = []

        for item in sorted_items[:self.max_push_per_cycle]:
            # Only siphon if below decay threshold
            if item["salience"] <= self.decay_threshold:
                # Generate embedding
                embedding = self.embed_text(item["content"])

                # Store in MemoryB with metadata
                self.memory_b.store(
                    content=item["content"],
                    emotion=item.get("emotion", "neutral"),
                    meaning=None,  # Could be generated via PostLLMCritic later
                    importance=item.get("salience", 0.5),
                    source="siphon_cycle",
                )

                # Remove from MemoryA buffer
                self.memory_a.buffer.remove(item)
                pushed.append(item)

        return pushed

    # -------------------------
    # Embedding helper
    # -------------------------
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for text.
        """
        return self.embedder.encode(text)

    # -------------------------
    # Optional decay update
    # -------------------------
    def decay_salience(self, decay_rate: float = 0.05):
        """
        Apply decay to all items in MemoryA over time.
        """
        for item in self.memory_a.buffer:
            item["salience"] *= (1 - decay_rate)
            # Keep salience non-negative
            item["salience"] = max(0.0, item["salience"])


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    from eve_agent.memory.memory_a import MemoryA
    from eve_agent.memory.memory_b import MemoryB

    mem_a = MemoryA(max_items=5)
    mem_b = MemoryB(max_items=50)

    # Add some items
    mem_a.add("User is worried about AI alignment", emotion="concerned")
    mem_a.add("User asked about agentic AI", emotion="curious")
    mem_a.add("User gave feedback on MemoryA", emotion="positive")
    mem_a.add("Short note", emotion=None)

    siphon = MemorySiphon(mem_a, mem_b, decay_threshold=0.4)

    # Apply decay
    siphon.decay_salience(decay_rate=0.1)

    # Push fading items into MemoryB
    pushed_items = siphon.siphon()
    print(f"Pushed items to MemoryB: {[i['content'] for i in pushed_items]}")

    # Check MemoryB contents
    print(f"MemoryB contents: {[m['content'] for m in mem_b.memories]}")