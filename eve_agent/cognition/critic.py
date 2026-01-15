# eve_agent/cognition/critic.py
import re
from typing import Dict
from eve_agent.llm.interface import LLMModule

class PostLLMCritic:
    """
    Evaluates Eve's responses using a secondary LLM (Llama 3.2).
    Scores responses along VAI axes:
    V: Validity (Logic/Contextual Truth)
    A: Affect (Emotional Resonance)
    I: Identity (Personality/Goal Alignment)
    """

    def __init__(self, crit_model: str = "llama3.2:latest"):
        # Dedicated LLM interface for the "Internal Critic"
        # Using Llama 3.2 for faster inference and better instruction following
        self.llm = LLMModule(model_name=crit_model, crit_model=crit_model)

    def evaluate(self, response: str, context: str) -> Dict[str, int]:
        """
        Evaluate a response and return structured VAI scores.
        Returns dict: {"V": int, "A": int, "I": int, "raw": str}
        """
        # Strictly formatted prompt to ensure the Critic model returns parseable data
        prompt = (
            f"### SYSTEM: INTERNAL CRITIC MODE\n"
            f"EVALUATE THE FOLLOWING RESPONSE:\n'{response}'\n\n"
            f"BASED ON THIS CONTEXT:\n'{context}'\n\n"
            "CRITERIA (1-5 Scale):\n"
            "V: Validity (Is it factually sound and relevant?)\n"
            "A: Affect (Does the tone match the intended emotion?)\n"
            "I: Identity (Does it sound like a helpful, curious agent?)\n\n"
            "INSTRUCTIONS: Respond ONLY with the format V:X, A:X, I:X. No prose."
        )

        eval_text = ""
        try:
            # We use the streaming generator but aggregate it for parsing
            for chunk in self.llm.send_prompt_stream(self.llm.model_name, prompt, chunk_size=50):
                eval_text += chunk

            # Regex extraction for the V:X, A:X, I:X pattern
            match_v = re.search(r'V:(\d)', eval_text)
            match_a = re.search(r'A:(\d)', eval_text)
            match_i = re.search(r'I:(\d)', eval_text)

            if match_v and match_a and match_i:
                return {
                    "V": int(match_v.group(1)),
                    "A": int(match_a.group(1)),
                    "I": int(match_i.group(1)),
                    "raw": eval_text.strip()
                }

        except Exception as e:
            print(f"[CRITIC ERROR] {e}")

        # Final Fallback: Neutral scores if the Critic model is offline or hallucinates
        return {"V": 3, "A": 3, "I": 3, "raw": eval_text.strip() if eval_text else "Parsing failed"}

# -------------------------
# Example usage
# -------------------------
if __name__ == "__main__":
    # Test the Critic's logic
    critic = PostLLMCritic()
    
    test_response = "I am excited to help you build your agentic framework!"
    test_context = "User is building an AI named Eve."
    
    print("Evaluating response...")
    scores = critic.evaluate(test_response, test_context)
    
    print(f"--- Scores ---")
    print(f"Validity: {scores['V']}/5")
    print(f"Affect:   {scores['A']}/5")
    print(f"Identity: {scores['I']}/5")
    print(f"Raw Output: {scores['raw']}")