# eve_agent/memory/tunnel.py

import time
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Optional

class MemoryTunnel:
    """
    Bridges MemoryA (working memory) and MemoryB (long-term memory).
    
    - Pulls relevant context from the past into the 'Now'.
    - Uses an Echo Filter to ensure retrieval is meaningful, not redundant.
    """

    def __init__(self, memory_a, memory_b, threshold: float = 0.4):
        """
        memory_a: instance of MemoryA (Working Memory)
        memory_b: instance of MemoryB (Long-term Memory)
        threshold: similarity threshold (0.0 to 1.0) to trigger recall
        """
        self.memory_a = memory_a
        self.memory_b = memory_b
        self.threshold = threshold

    # -------------------------
    # Activate tunnel: retrieve MemoryB items
    # -------------------------
    def activate(
        self, 
        trigger_content: str, 
        trigger_embedding: Optional[np.ndarray] = None, 
        min_age_seconds: int = 60
    ) -> List[Dict]:
        """
        Retrieves related items from MemoryB.
        - trigger_content: The text to search for.
        - trigger_embedding: Pre-calculated vector (optional).
        - min_age_seconds: Prevents recalling things said in the last minute.
        """
        if not self.memory_b.memories:
            return []

        # Use the encoder already present in MemoryB to save RAM
        if trigger_embedding is None:
            trigger_embedding = self.memory_b.encoder.encode(trigger_content).reshape(1, -1)

        current_time = time.time()
        scored = []
        
        for mem in self.memory_b.memories:
            # --- The Echo Filter ---
            # Skips items that are too new to be considered 'long-term'
            if current_time - mem["timestamp"] < min_age_seconds:
                continue

            mem_vec = mem.get("embedding")
            if mem_vec is not None:
                # Calculate semantic resonance
                sim = cosine_similarity(trigger_embedding, mem_vec.reshape(1, -1))[0][0]
                
                # Only keep memories that actually resonate
                if sim > self.threshold:
                    scored.append((sim, mem))

        # Sort by most relevant first
        scored.sort(key=lambda x: x[0], reverse=True)

        return [m for _, m in scored]

    # -------------------------
    # Direct Siphon
    # -------------------------
    def siphon_to_memory_b(self, mem_a_item: Dict, importance_factor: float = 1.0) -> Optional[str]:
        """
        Directly moves a specific item from MemoryA into MemoryB.
        """
        importance = mem_a_item.get("salience", 0.5) * importance_factor
        content = mem_a_item.get("content", "")
        emotion = mem_a_item.get("emotion", None)

        # Let MemoryB handle the storage and encoding internally
        return self.memory_b.store(
            content=content, 
            emotion=emotion, 
            importance=importance, 
            source="tunnel_siphon"
        )

# -------------------------
# Integration Logic (How to use it)
# -------------------------
if __name__ == "__main__":
    # This setup assumes your other classes exist in the same environment
    from eve_agent.memory.memory_a import MemoryA
    from eve_agent.memory.memory_b import MemoryB

    mem_a = MemoryA()
    mem_b = MemoryB(max_items=100)

    # 1. Eve remembers something from the past
    mem_b.store("Sam said he loves working on Python backends.", emotion="happy", importance=0.9)
    
    # 2. Fast forward time (simulated)
    # 3. Sam says something new
    new_input = "I'm thinking about refactoring the backend."
    
    tunnel = MemoryTunnel(mem_a, mem_b, threshold=0.3)
    
    # 4. The Tunnel retrieves the relevant past
    past_hits = tunnel.activate(new_input, min_age_seconds=0) # 0 for testing
    
    for hit in past_hits:
        print(f"Tunnel Recall: '{hit['content']}' (Similarity: {hit['id']})")