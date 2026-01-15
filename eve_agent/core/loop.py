# eve_agent/core/loop.py

import time
from typing import List, Dict, Generator, Any, Optional
from eve_agent.core.state import EveState
from eve_agent.memory.memory_a import MemoryA
from eve_agent.memory.memory_b import MemoryB
from eve_agent.affect.personality import PersonalityEngine
from eve_agent.affect.emotion import EmotionEngine
from eve_agent.cognition.pre_llm import PreLLMPromptBuilder
from eve_agent.llm.interface import LLMModule
from eve_agent.cognition.critic import PostLLMCritic
from eve_agent.memory.tunnel import MemoryTunnel
from eve_agent.reward.reward import RewardModule


class CognitiveLoop:
    """
    The Central Nervous System of Eve.
    Orchestrates the 10-step cognitive cycle in streaming mode.
    """

    def __init__(self):
        # 1. Memory Layers
        self.memory_a = MemoryA()
        self.memory_b = MemoryB()
        self.tunnel = MemoryTunnel(self.memory_a, self.memory_b)

        # 2. Affective Layers (Heart & Identity)
        self.personality = PersonalityEngine({"curiosity": 0.8, "helpfulness": 0.9, "empathy": 0.7})
        self.emotion = EmotionEngine()

        # 3. LLM & Cognition Pipeline
        self.pre_llm = PreLLMPromptBuilder()
        self.llm = LLMModule()
        self.critic = PostLLMCritic()
        self.reward = RewardModule()

        # 4. Global State Tracking
        self.state = EveState()

    def run_cycle_stream(self, user_input: str, chunk_size: int = 20) -> Generator[tuple[str, Optional[dict]], None, None]:
        """
        Executes one full cognitive cycle.
        Yields (chunk, None) for the UI, then ("", snapshot) for the backend.
        """
        
        # 0️⃣ Reset Cycle State
        self.state.reset_for_next_cycle()
        self.state.user_input = user_input

        # 1️⃣ Emotion: Immediate affective response to user input
        emotion_state = self.emotion.modulate(user_input)
        self.state.emotion = emotion_state

        # 2️⃣ MemoryA: Update working memory
        self.memory_a.add(user_input, emotion=emotion_state)
        active_mem_a_items = self.memory_a.raw()
        self.state.memory_a = [item["content"] for item in active_mem_a_items]

        # 3️⃣ MemoryTunnel: Associative recall (Long-term hits)
        self.state.memory_b_hits = self.tunnel.activate(user_input)

        # Siphon logic: Keep working memory lean by moving old items to Long-term
        if len(active_mem_a_items) >= self.memory_a.max_items:
            oldest_item = active_mem_a_items[0]
            self.tunnel.siphon_to_memory_b(oldest_item)

        # 4️⃣ Personality Snapshot: Capture baseline identity before drift
        self.state.personality = self.personality.snapshot()

        # 5️⃣ Pre-LLM: Construct the context-aware prompt
        memory_a_context = [f"[{item.get('salience',0.5):.2f}] {item['content']}" for item in active_mem_a_items]
        prompt = self.pre_llm.build_prompt(
            user_input=user_input,
            memory_a=memory_a_context,
            memory_b_hits=self.state.memory_b_hits,
            personality_traits=self.state.personality,
            emotion_state=emotion_state
        )
        self.state.prompt = prompt

        # 6️⃣ LLM: Streaming generation of the response
        full_response = ""
        # Note: We use the agentic streaming which later provides VAI scores
        for chunk in self.llm.generate_response(prompt, chunk_size=chunk_size):
            full_response += chunk
            yield chunk, None

        self.state.response = full_response

        # 7️⃣ Post-LLM: Internal Critique (Self-Reflection)
        critique = self.critic.evaluate(full_response, prompt)
        self.state.critique = critique

        # 8️⃣ Hesitation: Determine if the response requires caution
        hesitation = self.state.update_hesitation(
            critique=critique,
            emotion=emotion_state,
            memory_b_hits=self.state.memory_b_hits
        )
        self.state.notes['hesitation_level'] = hesitation

        # 9️⃣ Reward & Evolution: Learning from the interaction
        reward_score = self.reward.provide_feedback(critique)
        self.state.reward = reward_score

        # Apply feedback to personality (Real-time drift)
        feedback_map = {"helpfulness": reward_score, "curiosity": reward_score}
        self.personality.apply_feedback(feedback_map)

        # Update Long-term memory with the successful response
        self.memory_b.store(content=full_response, emotion=emotion_state, importance=reward_score)

        # 🔟 Final Yield: Return the complete cycle snapshot for logging/main.py
        yield "", self.state.snapshot()

# -------------------------
# Local Test Execution
# -------------------------
if __name__ == "__main__":
    loop = CognitiveLoop()
    print("--- EVE COGNITIVE TEST ---\n")
    for chunk, snapshot in loop.run_cycle_stream("Hello Eve, how do you feel about our progress?"):
        if chunk:
            print(chunk, end="", flush=True)
        if snapshot:
            print("\n\n--- INTERNAL SNAPSHOT ---")
            print(f"Emotion: {snapshot['emotion']}")
            print(f"Reward:  {snapshot['reward']}")
            print(f"Traits:  {snapshot['personality']}")