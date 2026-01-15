# eve_agent/reward/reward.py

from typing import Dict, List, Optional
from eve_agent.memory.memory_b import MemoryB
from eve_agent.affect.personality import PersonalityEngine

class RewardModule:
    """
    Tracks rewards from Post-LLM evaluations and adjusts Personality/MemoryB over time.
    """

    def __init__(self):
        self.history: List[Dict] = []  # Stores {"action": str, "reward": float}

    def provide_feedback(self, eval_dict: Dict[str, float], action: Optional[str] = "response_gen") -> float:
        """
        Convert evaluation dict to reward score [0,1].
        eval_dict can include keys like: relevance, consistency, helpfulness (0-10)
        """
        # Collect numeric scores only
        scores = [v for v in eval_dict.values() if isinstance(v, (int, float))]
        reward = sum(scores) / (len(scores) * 10.0) if scores else 0.0

        # Log the reward
        self.history.append({"action": action, "reward": reward})
        return reward

    def update_system(self, personality: PersonalityEngine, memory_b: MemoryB, recent_n: int = 1):
        """
        Update Personality traits and MemoryB importance based on average reward.
        - recent_n: number of latest MemoryB items to adjust
        """
        if not self.history:
            return

        avg_reward = sum(h["reward"] for h in self.history) / len(self.history)

        # Update a trait (example: helpfulness)
        personality.update({"helpfulness": avg_reward})

        # Update importance of recent MemoryB items
        if memory_b.memories:
            for mem in memory_b.memories[-recent_n:]:
                mem["importance"] = max(mem.get("importance", 0.5), avg_reward)

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    from eve_agent.affect.personality import PersonalityEngine
    from eve_agent.memory.memory_b import MemoryB

    personality = PersonalityEngine({"curiosity": 0.8, "helpfulness": 0.9})
    mem_b = MemoryB(max_items=100)

    # Add a MemoryB entry
    mem_b.store("User asked about agentic AI", emotion="curious", importance=0.7)

    reward_mod = RewardModule()

    eval_feedback = {"relevance": 8, "consistency": 9}
    reward = reward_mod.provide_feedback(eval_feedback)
    print("Reward:", reward)

    reward_mod.update_system(personality, mem_b)
    print("Personality traits:", personality.get_influence())
    print("MemoryB importance:", [m["importance"] for m in mem_b.memories])