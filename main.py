# main.py
import threading
import queue
import time
import json
from collections import defaultdict

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# --- Eve Agent Core ---
from eve_agent.core.loop import CognitiveLoop
from eve_agent.utils.visualizer import EveVisualizer

# -----------------------------
# SYSTEM GLOBALS
# -----------------------------
input_queue = queue.Queue(maxsize=20)
brain_busy = threading.Event()
engine_ready = threading.Event()

user_outboxes = defaultdict(queue.Queue)
session_initialized = defaultdict(bool)

# Unified cognitive engine
eve_brain: CognitiveLoop = None

# -----------------------------
# FASTAPI APP
# -----------------------------
app = FastAPI(title="Eve Agentic Framework")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# REQUEST MODEL
# -----------------------------
class PredictRequest(BaseModel):
    prompt: str
    user_id: str = "default_user"
    user_name: str = "Sam"

# -----------------------------
# SUBCONSCIOUS LOOP
# -----------------------------
def subconscious_cognition():
    global eve_brain

    while True:
        if not input_queue.empty() and not brain_busy.is_set():
            brain_busy.set()
            user_id, user_msg = input_queue.get()

            try:
                for chunk, snapshot in eve_brain.run_cycle_stream(user_msg):
                    if chunk:
                        user_outboxes[user_id].put({
                            "status": "ok",
                            "response": chunk,
                            "dominant_emotion": eve_brain.state.emotion,
                            "meta": {
                                "message_id": int(time.time() * 1000),
                                "personality": eve_brain.personality.snapshot()
                            }
                        })

                    if snapshot:
                        # VISUAL DASHBOARD: Output to terminal
                        EveVisualizer.print_cycle_header(snapshot['cycle_id'])
                        EveVisualizer.print_mood_indicator(
                            snapshot['emotion'], 
                            snapshot['reward'] or 0.0
                        )
                        EveVisualizer.print_vai_dashboard(snapshot['critique'])

            except Exception as e:
                print(f"[NEURAL ERROR] {e}")
                user_outboxes[user_id].put({
                    "status": "error",
                    "response": "My neural pathways crossed.",
                    "dominant_emotion": "neutral",
                    "meta": {"message_id": int(time.time() * 1000)}
                })

            brain_busy.clear()
        time.sleep(0.05) 

# -----------------------------
# STARTUP
# -----------------------------
@app.on_event("startup")
def boot():
    global eve_brain
    print("🚀 Initializing Eve's Cognitive Loop...")
    eve_brain = CognitiveLoop()
    threading.Thread(target=subconscious_cognition, daemon=True).start()
    engine_ready.set()
    print("🧠 Backend Ready. Agentic Eve online on Port 5000.")

# -----------------------------
# ENDPOINTS
# -----------------------------
@app.post("/predict")
def predict(req: PredictRequest):
    if not engine_ready.is_set():
        return {"status": "booting"}

    if not session_initialized[req.user_id]:
        session_initialized[req.user_id] = True
        ritual_line = f"A space opens. I am here with you, {req.user_name}."
        user_outboxes[req.user_id].put({
            "status": "ok",
            "response": ritual_line,
            "dominant_emotion": "neutral",
            "meta": {"message_id": int(time.time() * 1000)}
        })
        return {"status": "initiated"}

    input_queue.put((req.user_id, req.prompt))
    return {"status": "accepted"}

@app.get("/events/{user_id}")
def event_stream(user_id: str):
    def stream():
        while True:
            if not user_outboxes[user_id].empty():
                msg = user_outboxes[user_id].get()
                yield f"data: {json.dumps(msg)}\n\n"
            time.sleep(0.05)
    return StreamingResponse(stream(), media_type="text/event-stream")

# --- NEW: INTERNAL STATE MONITOR ---
@app.get("/internal/state")
def get_internal_state():
    """Returns the raw psychological and memory state of the agent."""
    if not eve_brain:
        return {"status": "error", "message": "Brain not initialized"}
    
    return {
        "personality": eve_brain.personality.snapshot(),
        "current_emotion": eve_brain.state.emotion,
        "memory_b_count": len(eve_brain.memory_b.memories),
        "recent_reward": eve_brain.state.reward,
        "last_critique": eve_brain.state.critique,
        "recent_context": eve_brain.state.memory_a[-3:] if eve_brain.state.memory_a else []
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)