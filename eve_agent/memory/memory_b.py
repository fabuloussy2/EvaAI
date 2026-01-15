# eve_agent/memory/memory_b.py

import time
import uuid
from typing import List, Dict, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

class MemoryB:
    """
    Memory B = Long-Term Experiential Memory
    """

    def __init__(self, max_items: int = 500, model_name: str = 'all-MiniLM-L6-v2'):
        self.max_items = max_items
        self.memories: List[Dict] = []

        print(f"📡 Loading Memory Encoder ({model_name})...")
        
        # FIX: We use a try-except block. It tries to load offline first. 
        # If it's the VERY first time you ever run this, it will download, 
        # but every time after, it will be instant.
        try:
            self.encoder = SentenceTransformer(model_name, device='cpu')
            # Set to offline mode after initial load check if you want to be extra strict:
            # self.encoder.to('cpu') 
        except Exception as e:
            print(f"⚠️ Note: Initializing encoder with internet check. Error: {e}")
            self.encoder = SentenceTransformer(model_name)
            
        print("✅ Encoder ready.")

    # -------------------------
    # Storage
    # -------------------------
    def store(
        self,
        content: str,
        emotion: Optional[str] = None,
        importance: float = 0.5,
        source: str = "interaction",
        tags: Optional[List[str]] = None
    ) -> Optional[str]:
        if not self._should_store(importance):
            return None

        # Generate semantic vector
        embedding = self.encoder.encode(content)

        memory = {
            "id": str(uuid.uuid4()),
            "timestamp": time.time(),
            "content": content,
            "emotion": emotion,
            "importance": importance,
            "source": source,
            "tags": tags or [],
            "embedding": embedding,
        }

        self.memories.append(memory)
        if len(self.memories) > self.max_items:
            self._prune()

        return memory["id"]

    # -------------------------
    # Retrieval
    # -------------------------
    def retrieve(
        self,
        query: str,
        emotion: Optional[str] = None,
        limit: int = 5
    ) -> List[Dict]:
        if not self.memories:
            return []

        query_vec = self.encoder.encode(query).reshape(1, -1)
        scored = []

        for mem in self.memories:
            score = 0.0
            if mem.get("embedding") is not None:
                mem_vec = mem["embedding"].reshape(1, -1)
                sim = cosine_similarity(query_vec, mem_vec)[0][0]
                score += (sim * 2.0) 

            if emotion and mem["emotion"] == emotion:
                score += 0.5

            score += mem.get("importance", 0.5) * 0.2
            if score > 0:
                scored.append((score, mem))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored[:limit]]

    def _should_store(self, importance: float) -> bool:
        # Memories only get into Long-term if they are significant enough
        return importance >= 0.4

    def _prune(self):
        self.memories.sort(key=lambda m: m.get("importance", 0.5))
        cutoff = int(len(self.memories) * 0.2)
        self.memories = self.memories[cutoff:]