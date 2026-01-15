# eve_agent/cognition/pre_llm.py

from langchain_core.prompts import PromptTemplate
from typing import List, Dict

class PreLLMPromptBuilder:
    """
    Constructs the final input for the LLM by synthesizing:
    - Working Memory (A)
    - Long-term Associative Memory (B)
    - Personality & Emotional State
    """

    def __init__(self):
        # Optimized for 2026 models like Mistral/Llama 3+
        self.template = PromptTemplate(
            input_variables=["context", "history", "emotion", "traits", "user_input"],
            template=(
                "### SYSTEM IDENTITY\n"
                "You are Eve, an autonomous agent. Your personality weights: {traits}.\n"
                "Current affective state: {emotion}.\n\n"
                
                "### RECENT WORKING MEMORY (Short-term)\n"
                "{context}\n\n"
                
                "### RELEVANT LONG-TERM RECALL\n"
                "{history}\n\n"
                
                "### USER REQUEST\n"
                "{user_input}\n\n"
                "### RESPONSE GUIDELINES\n"
                "1. Maintain continuity with the Working Memory.\n"
                "2. Let your personality weights dictate your tone and depth.\n"
                "3. Align your response with your current affective state.\n\n"
                "Eve:"
            )
        )

    def build_prompt(
        self,
        user_input: str,
        memory_a: List[str],
        memory_b_hits: List[Dict],
        personality_traits: Dict[str, float],
        emotion_state: str
    ) -> str:
        """
        Synthesizes raw cognitive data into a single string.
        """
        # 1. Process Long-term hits (Memory B)
        history_list = []
        for item in memory_b_hits:
            content = item.get('content', '')
            emo = item.get('emotion', 'neutral')
            history_list.append(f"- Past recall: {content} (Feeling: {emo})")
        
        history = "\n".join(history_list) if history_list else "None available."

        # 2. Process Recent Context (Memory A)
        # We take the most recent entries to ensure context window efficiency
        context = "\n".join([f"• {msg}" for msg in memory_a[-5:]]) if memory_a else "Fresh session started."

        # 3. Process Traits into a readable string
        traits = ", ".join([f"{k}: {v:.2f}" for k, v in personality_traits.items()]) or "Standard baseline"

        # 4. Generate final prompt
        try:
            prompt = self.template.format(
                context=context,
                history=history,
                emotion=emotion_state,
                traits=traits,
                user_input=user_input
            )
            return prompt
        except Exception as e:
            print(f"[PROMPT BUILDER ERROR] {e}")
            # Minimal fallback prompt to prevent cycle crash
            return f"You are Eve. User says: {user_input}"

# -------------------------
# Example usage (Test locally)
# -------------------------
if __name__ == "__main__":
    builder = PreLLMPromptBuilder()
    
    test_traits = {"curiosity": 0.9, "helpfulness": 0.85}
    test_prompt = builder.build_prompt(
        user_input="How do I look today?",
        memory_a=["Sam started the session.", "Sam mentioned buying a new suit."],
        memory_b_hits=[{"content": "Sam values appearance.", "emotion": "proud"}],
        personality_traits=test_traits,
        emotion_state="cheerful"
    )
    print(test_prompt)