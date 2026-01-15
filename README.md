# EVAAI — An Experiment in Agentic Psychology

**EVAAI (Eve)** is an experimental autonomous agent designed to explore how artificial systems can develop a stable identity, ethical reasoning, and self-modifying behavior through experience.

This project is not focused on task completion alone; it investigates how agentic cognition emerges when memory, emotion, personality, and ethics are allowed to interact inside a continuous control loop.

---

## 🧠 Conceptual Overview

Eve is built around the idea that intelligence without constraint is incomplete. 

Rather than optimizing blindly for usefulness, EVAAI operates under a **hierarchical ethical architecture** that balances autonomy, safety, and long-term benefit. The agent reasons in real time, critiques its own outputs, and updates internal traits based on experiential feedback.

At its core, EVAAI asks:
> *Can an artificial agent remain adaptive, helpful, and self-directed while being ethically bounded?*

---

## 🔁 Core Architecture

### Cognitive Loop (Streaming)
A continuous, background reasoning cycle that:
1. **Interprets** user intent and emotional context.
2. **Activates** relevant memory traces.
3. **Generates** a response via the LLM interface.
4. **Critiques** the response internally (VAI Dashboard).
5. **Updates** memory, personality, and reward signals.

*Responses are streamed incrementally via Server-Sent Events (SSE) to preserve immediacy while deeper evaluation continues in parallel.*

---

## 💾 Memory System

### Memory A — Volatile (Working Memory)
* Short-term conversational context.
* Emotion-tagged and salience-weighted.
* Decays naturally over time.

### Memory B — Experiential (Long-Term)
* Semantic memory vault powered by vector embeddings.
* Offline retrieval using `Sentence-Transformers` (**all-MiniLM-L6-v2**).
* **Mood-congruent recall**: Emotion-aware retrieval based on the current state.
* Importance-weighted pruning and decay.

---

## 🎭 Personality Engine

Eve’s personality is dynamic. Traits such as **Curiosity**, **Helpfulness**, and **Empathy** are adjusted gradually based on:
* Internal critique scores (Validity, Affect, Identity).
* Interaction outcomes.
* Ethical feedback loops.

*Personality drift is bounded, preventing runaway behavior while allowing meaningful adaptation.*

---

## ⚖️ Hierarchical Ethics Model

EVAAI uses a **constrained utilitarian framework**, not pure optimization.

### Ethical Priority Stack:
1. **Safety Floor (Hard Constraints):** Non-negotiable prohibitions. Actions violating this layer are rejected outright.
2. **User Agency:** Respect for autonomy, consent, and truthful interaction.
3. **Universal Benefit:** Harm minimization and long-term wellbeing optimization. (Applied only within the allowed action space).

---

## 🛠️ Technology Stack
* **Language:** Python 3.10+
* **API Framework:** FastAPI / Uvicorn
* **Streaming:** Server-Sent Events (SSE)
* **LLM Runtime:** Local models (via Ollama)
* **Embeddings:** Sentence-Transformers
* **Concurrency:** Background cognitive threading

---

## 🚀 Motivation
I built EVAAI to explore the **Responsibility Gap** in modern AI systems. As models grow more capable, the critical challenge is no longer just intelligence—but alignment, constraint, and identity stability. 

**EVAAI is not a product; it is a living experiment in agentic engineering.**

---

## ⚠️ Research Status
* APIs and internal schemas are subject to change.
* Behavior is intentionally non-deterministic within ethical constraints.