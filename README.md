# Magicpin AI Challenge: Vera Bot Implementation

## Approach
Our implementation uses a single-prompt composition approach powered by `gemini-3.8-flash` through the new `google-genai` SDK. The architecture revolves around a robust `FastAPI` web server that handles the full lifecycle of the bot:
1. **Context Management**: We receive incremental context updates across category, merchant, customer, and trigger boundaries and maintain this state in-memory.
2. **Proactive Composition (`/v1/tick`)**: Every tick, we process available triggers and format them into an integrated JSON prompt for the LLM. The LLM acts as the Vera persona, strictly evaluating voice guidelines, avoiding generic language, and utilizing compulsion levers (e.g., specificity, loss aversion).
3. **Reactive Handling (`/v1/reply`)**: When a merchant or customer replies, we feed the entire conversation history along with their profile back into the LLM. We've implemented specific LLM instructions to detect canned auto-replies, intent handoff, and hostility, instructing the bot to output structured actions (`send`, `wait`, or `end`).

## Trade-offs Made
* **In-memory State**: We opted for simple in-memory dictionaries for context and conversation state. While this works beautifully for a 60-minute simulation with ~250 context files, in a true production environment, this state would need to be moved to Redis or PostgreSQL to handle distributed workers and persistence.
* **Single Prompt vs Multi-Agent**: We chose a monolithic prompt that handles all trigger types rather than a complex routing layer. Given the powerful reasoning capabilities of modern LLMs (like `gemini-3.8-flash`), a single well-structured system prompt reduces latency, which is crucial for the strict 30-second timeout per turn.

## What Additional Context Would Help
* **Historical successful campaigns**: If we had a dataset mapping specific historical triggers to actual merchant response rates, we could fine-tune or few-shot prompt the model to adopt the highest-converting copy styles.
* **More granular peer benchmarks**: Giving the model access to specific competitor actions (e.g., "3 dentists within 1km just lowered their cleaning price") rather than just aggregate peer CTRs could unlock even more compelling, hyper-local messaging.

## Setup Instructions
To run this bot locally for evaluation against the `judge_simulator.py`:
1. Ensure Python 3.10+ is installed.
2. Install dependencies: `pip install fastapi uvicorn pydantic google-genai`
3. Set your environment variable: `export GEMINI_API_KEY="your_api_key"` (or `$env:GEMINI_API_KEY="..."` on Windows).
4. Start the server: `uvicorn bot:app --host 0.0.0.0 --port 8080`
