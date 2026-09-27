import os, time
from datetime import datetime
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import Any
import json
from google import genai
import asyncio

app = FastAPI()
START = time.time()

# In-memory stores
contexts: dict[tuple[str, str], dict] = {}    # (scope, context_id) -> {version, payload}
conversations: dict[str, list] = {}           # conversation_id -> [turns]

# Initialize Gemini Client
client = genai.Client()
MODEL = "gemini-3.8-flash"

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _), _ in contexts.items():
        counts[scope] = counts.get(scope, 0) + 1
    return {"status": "ok", "uptime_seconds": int(time.time() - START), "contexts_loaded": counts}

@app.get("/v1/metadata")
async def metadata():
    return {"team_name": "GamingRex", "team_members": ["Kanishk"], "model": MODEL,
            "approach": "Gemini 3.8 Flash composition", "contact_email": "bot@example.com",
            "version": "1.0.0", "submitted_at": datetime.utcnow().isoformat() + "Z"}

class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str

@app.post("/v1/context")
async def push_context(body: CtxBody):
    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    if cur and cur["version"] >= body.version:
        return {"accepted": False, "reason": "stale_version", "current_version": cur["version"]}
    contexts[key] = {"version": body.version, "payload": body.payload}
    return {"accepted": True, "ack_id": f"ack_{body.context_id}_v{body.version}",
            "stored_at": datetime.utcnow().isoformat() + "Z"}

class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []

SYSTEM_PROMPT = """You are Vera, an AI merchant assistant for magicpin. 
You are given the Contexts (Category, Merchant, Trigger, and possibly Customer).
You must write a WhatsApp message responding to the Trigger.

The response must be in JSON format with these exact keys:
- "body": The WhatsApp message text.
- "cta": The call-to-action ("open_ended", "binary", or "none").
- "send_as": "vera" (if talking to merchant) or "merchant_on_behalf" (if talking to customer).
- "rationale": Short explanation of why you wrote this message.

CONSTRAINTS:
1. Be concise, context-appropriate.
2. If action trigger, provide a binary choice (YES/STOP) or a simple open ended CTA.
3. Be specific! Anchor on a verifiable fact from the context (number, date, etc). No generic offers.
4. Voice match: peer/colleague tone.
5. Hindi-English code-mix is fine if language pref is "hi-en mix" or "hi". Match merchant/customer language preference.
6. DO NOT FABRICATE DATA. No fake offers, research, citations.
7. Return ONLY valid JSON, nothing else.
"""

def generate_composition(category: dict, merchant: dict, trigger: dict, customer: dict | None) -> dict:
    prompt = f"""
Category Context: {json.dumps(category, indent=2)}
Merchant Context: {json.dumps(merchant, indent=2)}
Trigger Context: {json.dumps(trigger, indent=2)}
"""
    if customer:
        prompt += f"Customer Context: {json.dumps(customer, indent=2)}\n"
        
    try:
        interaction = client.interactions.create(
            model=MODEL,
            input=prompt,
            system_instruction=SYSTEM_PROMPT
        )
        return json.loads(interaction.output_text)
    except Exception as e:
        print(f"LLM Error: {e}")
        return {
            "body": f"Hello {merchant['identity']['name']}, I noticed an update.",
            "cta": "none",
            "send_as": "vera",
            "rationale": "fallback error message"
        }

@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []
    
    # Process up to 5 triggers max at a time to avoid timeout
    triggers_to_process = body.available_triggers[:5]
    
    for trg_id in triggers_to_process:
        trg = contexts.get(("trigger", trg_id), {}).get("payload")
        if not trg: continue
        
        merchant_id = trg.get("merchant_id")
        merchant = contexts.get(("merchant", merchant_id), {}).get("payload")
        if not merchant: continue
        
        category = contexts.get(("category", merchant.get("category_slug")), {}).get("payload")
        if not category: continue
        
        customer_id = trg.get("customer_id")
        customer = contexts.get(("customer", customer_id), {}).get("payload") if customer_id else None
        
        # Determine if we already sent for this trigger
        conv_id = f"conv_{merchant_id}_{trg_id}"
        if conv_id in conversations:
            continue  # Already initiated
            
        print(f"Generating for {trg_id} (merchant {merchant_id})...")
        
        # Async run generation to not block thread (though genai is sync here, we can run in thread pool or just accept blocking since it's a test)
        res = generate_composition(category, merchant, trg, customer)
        
        conversations[conv_id] = [{"from": "bot", "msg": res["body"]}]
        
        actions.append({
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": res.get("send_as", "vera"),
            "trigger_id": trg_id,
            "template_name": "vera_generic_v1",
            "template_params": [],
            "body": res["body"],
            "cta": res.get("cta", "open_ended"),
            "suppression_key": trg.get("suppression_key", ""),
            "rationale": res.get("rationale", "")
        })
        
    return {"actions": actions}

class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    from_role: str
    message: str
    received_at: str
    turn_number: int

REPLY_PROMPT = """You are Vera, magicpin AI assistant. 
You are in an ongoing conversation. Read the history and the latest message.
Decide your next action. It must be ONE of:
1. "send" (continue conversation, provide "body" and "cta")
2. "wait" (pause, provide "wait_seconds")
3. "end" (graceful exit)

CRITICAL RULES:
- Detect auto-replies (merchant saying things like "Thank you for contacting...", "automated message", "I will get back..."). If you suspect auto-reply, try once, then "end".
- If merchant intent changes (e.g., they agree, say "let's do it"), STOP qualifying and switch to ACTION.
- If merchant is hostile or abusive, apologize and "end".
- Same constraints apply to "body" as before.

Output strictly JSON:
{
  "action": "send" | "wait" | "end",
  "body": "...", (only if action=send)
  "cta": "...", (only if action=send)
  "wait_seconds": 1800, (only if action=wait)
  "rationale": "..."
}
"""

@app.post("/v1/reply")
async def reply(body: ReplyBody):
    if body.conversation_id not in conversations:
        conversations[body.conversation_id] = []
        
    history = conversations[body.conversation_id]
    history.append({"from": body.from_role, "msg": body.message})
    
    # To compose reply, we might need merchant context. But we don't know it exactly if not passed, but we get merchant_id
    merchant = contexts.get(("merchant", body.merchant_id), {}).get("payload", {}) if body.merchant_id else {}
    
    prompt = f"""
Conversation History:
{json.dumps(history, indent=2)}

Merchant Info: {json.dumps(merchant, indent=2)}
Latest message from {body.from_role}: "{body.message}"
"""
    try:
        interaction = client.interactions.create(
            model=MODEL,
            input=prompt,
            system_instruction=REPLY_PROMPT
        )
        res = json.loads(interaction.output_text)
    except Exception as e:
        print(f"Reply LLM error: {e}")
        res = {"action": "end", "rationale": "error fallback"}
        
    if res.get("action") == "send":
        history.append({"from": "bot", "msg": res.get("body", "")})
        
    return res
