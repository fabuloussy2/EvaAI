# eve_agent/cognition/post_llm.py
from typing import List, Dict, Tuple, Optional
import re

class PostLLMCritic:
    """
    The Internal Judge.
    Evaluates LLM responses based on Validity, Affect, and Identity (VAI).
    """
    def __init__(self):
        pass

    def evaluate(self, response: str, prompt: str) -> Dict[str, float]:
        """
        In a real scenario, this might call a smaller model (Mistral/TinyLlama)
        to judge the response. Here, it provides the structure for the loop.
        """
        # Placeholder for VAI logic: 
        # V: Validity (Logic/Fact)
        # A: Affect (Emotional Tone match)
        # I: Identity (Personality alignment)
        return {"V": 0.8, "A": 0.9, "I": 0.85}


class PostLLMSelector:
    """
    The Executive Function.
    Decides how 'smooth' the response is and manages internal friction.
    """
    def __init__(self, friction_window: int = 3):
        self.friction_window = friction_window
        self.recent_friction: List[float] = []

    def compute_friction(
        self,
        critique_scores: Dict[str, float],
        heart_state: Dict,
        personality: Dict[str, float]
    ) -> float:
        """
        Calculates a 'Friction' score (0 to 1). 
        High friction means Eve is struggling to align her thoughts with her personality.
        """
        # 1. Base score from Critic (Average of VAI)
        avg_critique = sum(critique_scores.values()) / len(critique_scores)

        # 2. Emotional Coherence influence
        coherence = heart_state.get("coherence", 0.5)
        
        # 3. Personality bias (Helpful agents have less friction when scores are high)
        helpfulness = personality.get("helpfulness", 0.5)
        
        # Calculate raw normalized score
        # High critique + High coherence = Low Friction
        raw_performance = (avg_critique * 0.7) + (coherence * 0.3)
        
        # Apply helpfulness multiplier (being helpful makes internal alignment easier)
        raw_performance += (helpfulness * 0.1)

        # Friction is the inverse of performance (clamped 0-1)
        friction = max(0.0, min(1.0, 1.0 - raw_performance))
        
        # Update friction memory
        self.recent_friction.append(friction)
        if len(self.recent_friction) > self.friction_window:
            self.recent_friction.pop(0)
            
        return friction

    def get_friction_baseline(self) -> float:
        """Returns the average friction over the last N cycles."""
        if not self.recent_friction:
            return 0.0
        return sum(self.recent_friction) / len(self.recent_friction)