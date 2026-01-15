# eve_agent/core/state.py

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import time
import uuid
from copy import deepcopy

@dataclass
class EveState:
    """
    Central state for each cognitive cycle.
    Acts as the 'Internal Blackboard' where modules read and write data.
    """
    cycle_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)

    # Inputs and Context
    user_input: Optional[str] = None
    memory_a: List[Dict[str, Any]] = field(default_factory=list)  # Working Memory items
    memory_b_hits: List[Dict[str, Any]] = field(default_factory=list)  # Long-term recall

    # Affective State
    emotion: str = "neutral"
    personality: Dict[str, float] = field(default_factory=dict)

    # LLM Processing
    prompt: Optional[str] = None
    response: Optional[str] = None

    # Post-Processing & Feedback
    critique: Dict[str, Any] = field(default_factory=dict)
    reward: Optional[float] = None
    notes: Dict[str, Any] = field(default_factory=dict)

    def reset_for_next_cycle(self):
        """Clears temporary data while keeping the class instance alive."""
        self.cycle_id = str(uuid.uuid4())
        self.timestamp = time.time()
        self.user_input = None
        self.memory_a.clear()
        self.memory_b_hits.clear()
        self.prompt = None
        self.response = None
        self.critique.clear()
        self.reward = None
        self.notes.clear()

    def snapshot(self) -> Dict[str, Any]:
        """Returns a serializable dictionary of the current state for main.py."""
        return {
            "cycle_id": self.cycle_id,
            "timestamp": self.timestamp,
            "user_input": self.user_input,
            "memory_a": deepcopy(self.memory_a),
            "memory_b_hits": deepcopy(self.memory_b_hits),
            "emotion": self.emotion,
            "personality": deepcopy(self.personality),
            "prompt": self.prompt,
            "response": self.response,
            "critique": deepcopy(self.critique),
            "reward": self.reward,
            "notes": deepcopy(self.notes),
        }

    def update_hesitation(
        self,
        critique: Optional[Dict[str, Any]] = None,
        emotion: Optional[str] = None,
        memory_b_hits: Optional[List[Dict[str, Any]]] = None,
    ) -> float:
        """
        Calculates how 'unsure' Eve is about her response [0.0 - 1.0].
        If hesitation is high (>0.6), Eve may add self-reflective prefixes.
        """
        score = 0.0

        # 1. Emotion Factor: Stress increases hesitation
        current_emo = emotion or self.emotion
        uncertain_emotions = ["concerned", "uncertain", "anxious", "confused"]
        if current_emo in uncertain_emotions:
            score += 0.4
        elif current_emo in ["neutral", "calm"]:
            score += 0.1

        # 2. Critique Factor: Low VAI scores increase hesitation
        # We look for Validity (V), Affect (A), and Identity (I) from PostLLMCritic
        if critique:
            # V, A, I are usually 1-5. We normalize them.
            v_score = critique.get("V", 3)
            a_score = critique.get("A", 3)
            i_score = critique.get("I", 3)
            
            # If scores are below 3, increase hesitation
            avg_vai = (v_score + a_score + i_score) / 3
            score += (5 - avg_vai) * 0.15 

        # 3. Memory Factor: Lack of context makes Eve cautious
        hits = memory_b_hits if memory_b_hits is not None else self.memory_b_hits
        if not hits:
            score += 0.25  # High hesitation if no long-term memory found
        elif len(hits) < 2:
            score += 0.1

        # Final Clamp
        hesitation = min(max(score, 0.0), 1.0)
        self.notes["hesitation"] = hesitation
        return hesitation