# eve_agent/affect/personality.py

from typing import Dict
from copy import deepcopy

class PersonalityEngine:
    """
    Personality engine with slow-drift updates influenced by Memory B and reward signals.

    - Traits: key tendencies (curiosity, helpfulness, empathy...)
    - Slow drift: personality changes gradually
    - Feedback integration: immediate effect from rewards
    """

    def __init__(self, initial_traits: Dict[str, float]):
        self.traits = deepcopy(initial_traits)
        self.min_trait_value = 0.0
        self.max_trait_value = 1.0
        self.drift_rate = 0.05  # max adjustment per MemoryB update
        self.feedback_rate = 0.1  # immediate effect rate for reward signals

    # -------------------------
    # Trait influence for prompts
    # -------------------------
    def get_influence(self) -> Dict[str, float]:
        """
        Return current trait values (useful for PreLLM prompts or logging)
        """
        return deepcopy(self.traits)

    def get_influence_str(self) -> str:
        """
        Return a string describing current personality influence.
        """
        return ", ".join([f"{k}: {v:.2f}" for k, v in self.traits.items()])

    # -------------------------
    # Slow-drift update via MemoryB
    # -------------------------
    def update_from_memory(self, memory_signals: Dict[str, float]):
        """
        Adjust personality slowly based on long-term identity signals.
        memory_signals: {"curiosity": 0.8, "empathy": 0.6, ...}
        """
        for trait, signal_value in memory_signals.items():
            if trait not in self.traits:
                self.traits[trait] = signal_value
            else:
                delta = signal_value - self.traits[trait]
                self.traits[trait] += delta * self.drift_rate
                self.traits[trait] = max(self.min_trait_value, min(self.max_trait_value, self.traits[trait]))

    # -------------------------
    # Immediate reward feedback
    # -------------------------
    def apply_feedback(self, feedback: Dict[str, float]):
        """
        Immediate effect on traits (e.g., from RewardModule)
        feedback: {"curiosity": 0.9, "helpfulness": 0.8}
        """
        for trait, value in feedback.items():
            if trait in self.traits:
                delta = value - self.traits[trait]
                self.traits[trait] += delta * self.feedback_rate
                self.traits[trait] = max(self.min_trait_value, min(self.max_trait_value, self.traits[trait]))

    # -------------------------
    # Optional snapshot for logging or prompt
    # -------------------------
    def snapshot(self) -> Dict[str, float]:
        return deepcopy(self.traits)


# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    from eve_agent.memory.memory_b import MemoryB

    mb = MemoryB(max_items=100)
    mb.store(
        "User is building Eve as agentic AI",
        emotion="curious",
        importance=0.8
    )
    mb.store(
        "User gives positive feedback",
        emotion="happy",
        importance=0.6
    )

    personality = PersonalityEngine({"curiosity": 0.8, "helpfulness": 0.9, "empathy": 0.7})

    # MemoryB → personality signal
    identity_signals = mb.summarize_identity_signal()  # e.g., {"curious":1.4,"happy":0.6}
    emotion_to_trait = {"curious": "curiosity", "happy": "helpfulness", "concerned": "empathy"}
    trait_signals = {emotion_to_trait.get(k, k): v for k, v in identity_signals.items()}

    personality.update_from_memory(trait_signals)

    # Reward feedback
    reward_feedback = {"helpfulness": 0.95}
    personality.apply_feedback(reward_feedback)

    print("Personality traits (dict):", personality.snapshot())
    print("Personality traits (str):", personality.get_influence_str())