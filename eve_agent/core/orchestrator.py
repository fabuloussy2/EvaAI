# eve_agent/core/orchestrator.py

import time
from typing import List, Dict, Any
from eve_agent.core.state import EveState

class EveOrchestrator:
    """
    The Central Conductor.
    Coordinates the flow of data from User Input -> Memory -> Heart -> LLM -> Reflection.
    """

    def __init__(
        self,
        emotion_engine,
        memory_a,
        memory_b,
        tunnel,
        personality_engine,
        pre_llm,
        llm,            # LLMModule instance
        post_llm,       # PostLLMCritic instance
        reward_module,
    ):
        self.emotion_engine = emotion_engine
        self.memory_a = memory_a
        self.memory_b = memory_b
        self.tunnel = tunnel
        self.personality_engine = personality_engine
        self.pre_llm = pre_llm
        self.llm = llm
        self.post_llm = post_llm
        self.reward_module = reward_module

    def run_cycle_stream(self, user_input: str):
        """
        Executes a cognitive cycle while yielding response chunks for the UI.
        """
        # --- PHASE 1: AWARENESS ---
        state = EveState()
        state.user_input = user_input

        # 1. Update Heart (Emotion)
        state.emotion = self.emotion_engine.update(user_input)

        # 2. Update Attention (Memory A)
        self.memory_a.add(user_input, emotion=state.emotion)
        state.memory_a = self.memory_a.raw()

        # 3. Activate Tunnel (Memory B Retrieval & Siphon check)
        # We look for memories related to the current input
        state.add_memory_b_hits(self.tunnel.activate(user_input))

        # Check for Siphon: If Memory A is getting crowded, move old thoughts to Memory B
        if len(self.memory_a) >= self.memory_a_max_items_limit(): 
             # Logic to siphon the oldest/lowest salience item
             pass 

        # 4. Identity Snapshot
        state.personality = self.personality_engine.snapshot()

        # --- PHASE 2: COGNITION ---
        
        # 5. Build the Lens (Prompt)
        state.prompt = self.pre_llm.build_prompt(
            user_input=state.user_input,
            memory_a=[m["content"] for m in state.memory_a],
            memory_b_hits=state.memory_b_hits,
            personality_traits=state.personality,
            emotion_state=state.emotion
        )

        # 6. Generate & Stream (Yield chunks to the UI immediately)
        full_response = ""
        # We call generate_response from your interface.py
        for chunk in self.llm.generate_response(state.prompt, chunk_size=20):
            full_response += chunk
            yield chunk, None # Yielding (text_chunk, state_object)

        state.response = full_response

        # --- PHASE 3: REFLECTION ---

        # 7. Critique the output (VAI Scores)
        state.critique = self.post_llm.evaluate(state.response, state.prompt)

        # 8. Calculate Reward & Hesitation
        state.reward = self.reward_module.compute(state.critique)
        state.update_hesitation()

        # 9. Learning & Consolidation
        # Store Eve's own response in her long-term memory
        self.memory_b.store(
            content=state.response,
            emotion=state.emotion,
            importance=0.6,
            source="self_expression"
        )

        # Update Personality Drift based on the cycle outcome
        self.personality_engine.update(state)
        
        # Final yield to provide the full completed state back to the caller
        yield "", state

    def memory_a_max_items_limit(self):
        # Helper to check MemoryA constraints
        return getattr(self.memory_a, 'max_items', 7)

# -------------------------
# Integration Example
# -------------------------
if __name__ == "__main__":
    # In your main.py, you would use it like this:
    # for chunk, final_state in orchestrator.run_cycle_stream("Hello Eve"):
    #     if chunk:
    #         send_to_sse(chunk)
    #     if final_state:
    #         log_cycle(final_state)
    pass