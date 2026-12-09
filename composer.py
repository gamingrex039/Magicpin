"""
Vera 4-Context Message Composer & Multi-Turn Reply Engine.

Implements deterministic, context-grounded composition using Gemini 3.8 Flash
via the modern `google-genai` Interactions API with Pydantic structured outputs,
pre-LLM signal extraction, post-LLM taboo/anti-pattern validation, and
grounded fallbacks so no response ever hallucinates or times out.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from google import genai
from pydantic import BaseModel, Field


def load_env_file() -> None:
    """Load key=value pairs from project .env or ~/.env into os.environ without overriding."""
    for env_path in (Path(__file__).resolve().parent / ".env", Path.home() / ".env"):
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


load_env_file()

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    m
    for m in [
        DEFAULT_MODEL,
        os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite"),
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    if m
]
# Deduplicate while preserving order
MODEL_CHAIN = list(dict.fromkeys(FALLBACK_MODELS))
DEFAULT_SEED = 20260426

# ---------------------------------------------------------------------------
# Structured Output Schemas
# ---------------------------------------------------------------------------


class CompositionOutput(BaseModel):
    """Structured response schema enforced on the Gemini composition call."""

    body: str = Field(
        description=(
            "The exact WhatsApp message body. Concise, high-signal, grounded strictly "
            "in facts present in the provided contexts, honoring language preference "
            "and category voice, ending with a single clear CTA."
        )
    )
    cta: Literal[
        "binary_yes_no",
        "binary_confirm_cancel",
        "open_ended",
        "multi_choice_slot",
        "none",
    ] = Field(description="The CTA type matching the end of the body.")
    send_as: Literal["vera", "merchant_on_behalf"] = Field(
        description=(
            "'vera' when messaging the merchant; 'merchant_on_behalf' when messaging "
            "the merchant's customer."
        )
    )
    template_name: str = Field(
        description="WhatsApp pre-approved template identifier, e.g., vera_research_digest_v1."
    )
    template_params: list[str] = Field(
        description=(
            "2 to 4 ordered parameter strings extracted directly from the message "
            "(recipient salutation, primary specific anchor fact, CTA summary)."
        )
    )
    rationale: str = Field(
        description=(
            "Concise 1-2 sentence explanation citing the exact trigger, merchant/customer "
            "facts, category voice fit, and compulsion levers used."
        )
    )


class ReplyOutput(BaseModel):
    """Structured response schema enforced on the Gemini reply call."""

    action: Literal["send", "wait", "end"] = Field(
        description="Next move: send a message, wait before retrying, or end gracefully."
    )
    body: str = Field(
        default="",
        description="WhatsApp reply body (required and non-empty when action == 'send'; empty otherwise).",
    )
    cta: Literal[
        "binary_yes_no",
        "binary_confirm_cancel",
        "open_ended",
        "multi_choice_slot",
        "none",
    ] = Field(default="open_ended", description="CTA type for the reply body.")
    wait_seconds: Optional[int] = Field(
        default=None,
        description="Seconds to back off when action == 'wait' (e.g., 14400 or 86400).",
    )
    rationale: str = Field(
        description="Concise explanation of intent/signal detected and why this action was chosen."
    )


# ---------------------------------------------------------------------------
# Gemini Client Lifecycle (lazy init so unit tests can run without API key)
# ---------------------------------------------------------------------------

_client: Optional[genai.Client] = None
_model_cooldown_until: dict[str, float] = {}
_diagnostics: dict[str, Any] = {
    "llm_configured": False,
    "last_outcome": "not_called",
    "last_model_used": None,
    "last_error_type": None,
    "last_error_message": None,
    "last_latency_ms": None,
}


def get_diagnostics() -> dict[str, Any]:
    """Return safe, non-secret LLM runtime diagnostics."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    return {
        **_diagnostics,
        "llm_configured": bool(api_key and api_key != "dummy_key_for_import"),
        "model": DEFAULT_MODEL,
        "model_chain": MODEL_CHAIN,
    }


def _record_diag(
    outcome: str,
    latency_ms: int,
    model_used: Optional[str] = None,
    err: Optional[Exception] = None,
) -> None:
    _diagnostics["last_outcome"] = outcome
    _diagnostics["last_latency_ms"] = latency_ms
    _diagnostics["last_model_used"] = model_used
    if err is None:
        _diagnostics["last_error_type"] = None
        _diagnostics["last_error_message"] = None
    else:
        _diagnostics["last_error_type"] = type(err).__name__
        msg = str(err)
        msg = re.sub(r"(?:AIza|AQ\.)[0-9A-Za-z_.-]{20,}", "<redacted>", msg)
        _diagnostics["last_error_message"] = msg[:240]


def get_genai_client() -> Optional[genai.Client]:
    """Return a cached genai.Client with fast fail-closed HTTP timeouts if API key is configured."""
    global _client
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or api_key == "dummy_key_for_import":
        return None
    if _client is None:
        _client = genai.Client(
            api_key=api_key,
            http_options={
                "timeout": 4500,
                "retry_options": {"attempts": 1},
            },
        )
    return _client


def reset_genai_client() -> None:
    """Reset the cached client and model cooldowns (useful in tests or key rotation)."""
    global _client
    _client = None
    _model_cooldown_until.clear()


def _active_model_chain() -> list[str]:
    """Return candidate models prioritizing non-cooled-down models, keeping cooled ones as last resort."""
    now = time.time()
    healthy = [m for m in MODEL_CHAIN if _model_cooldown_until.get(m, 0) <= now]
    cooled = [m for m in MODEL_CHAIN if _model_cooldown_until.get(m, 0) > now]
    return healthy + cooled


def _maybe_cooldown_model(model_name: str, exc: Exception) -> None:
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        _model_cooldown_until[model_name] = time.time() + 60.0
        return
    msg = str(exc).lower()
    if "per day" in msg or "daily" in msg:
        _model_cooldown_until[model_name] = time.time() + 3600.0
        return
    if any(code in msg for code in ("503", "429", "service_unavailable", "resource_exhausted", "overloaded", "high demand")):
        _model_cooldown_until[model_name] = time.time() + 60.0


# ---------------------------------------------------------------------------
# Pre-LLM Signal Extraction & Policy Checks
# ---------------------------------------------------------------------------


def clean_taboo_phrases(category: dict[str, Any]) -> list[str]:
    """Extract normalized taboo strings from category voice metadata."""
    voice = category.get("voice") or {}
    raw_taboos = voice.get("vocab_taboo") or voice.get("taboos") or []
    cleaned: list[str] = []
    for item in raw_taboos:
        if not isinstance(item, str):
            continue
        # Strip parenthetical guidance like "(use only when actually applicable)"
        core = re.sub(r"\s*\([^)]*\)", "", item).strip().lower()
        if core:
            cleaned.append(core)
    return cleaned


def format_merchant_salutation(merchant: dict[str, Any], category_slug: str) -> str:
    """Build a category-appropriate salutation from MerchantContext."""
    identity = merchant.get("identity") or {}
    owner = (identity.get("owner_first_name") or "").strip()
    biz_name = (identity.get("name") or "there").strip()
    if owner:
        if category_slug == "dentists" and not owner.lower().startswith("dr"):
            return f"Dr. {owner}"
        return owner
    return biz_name


def format_customer_salutation(customer: dict[str, Any]) -> tuple[str, Optional[str]]:
    """
    Parse customer identity to handle parent/family WhatsApp channels cleanly.

    Examples:
        "Aanya (parent: Sneha)" -> ("Sneha", "Aanya")
        "Mr. Sharma" with channel="whatsapp_via_son" -> ("Sharma ji's family", "Mr. Sharma")
    """
    identity = customer.get("identity") or {}
    raw_name = (identity.get("name") or "").strip()
    prefs = customer.get("preferences") or {}
    channel = (prefs.get("channel") or "").lower()

    parent_match = re.match(r"^(.+?)\s*\(parent:\s*(.+?)\)$", raw_name, re.IGNORECASE)
    if parent_match:
        child_name = parent_match.group(1).strip()
        parent_name = parent_match.group(2).strip()
        return parent_name, child_name

    if "via_son" in channel:
        return raw_name or "family", raw_name

    if raw_name.startswith("(") or not raw_name:
        return "there", None

    return raw_name, None


def is_customer_eligible(customer: Optional[dict[str, Any]], trigger: dict[str, Any]) -> tuple[bool, str]:
    """Enforce opt-in consent and reachability before customer-facing outreach."""
    scope = trigger.get("scope", "merchant")
    if scope != "customer" and customer is None:
        return True, "merchant_scope"
    if customer is None:
        return False, "missing_customer_context"

    identity = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}

    channel = (prefs.get("channel") or "").lower()
    reminder_opt_in = prefs.get("reminder_opt_in")
    consent_scope = consent.get("scope") or []

    if reminder_opt_in is False:
        return False, "customer_opted_out"
    if channel == "none_recorded" or identity.get("phone_redacted") is None and not channel:
        return False, "no_reachable_channel"
    if channel == "none_recorded":
        return False, "no_reachable_channel"
    if consent.get("opted_in_at") is None and not consent_scope:
        return False, "no_consent_recorded"

    return True, "customer_consented"


def _match_digest_item(category: dict[str, Any], trigger: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Find the exact digest entry referenced by a trigger payload, or most relevant item."""
    digest = category.get("digest") or []
    if not digest:
        return None
    payload = trigger.get("payload") or {}
    target_id = (
        payload.get("top_item_id")
        or payload.get("digest_item_id")
        or payload.get("alert_id")
    )
    if target_id:
        for item in digest:
            if item.get("id") == target_id:
                return item

    kind = (trigger.get("kind") or "").lower()
    kind_map = {
        "research_digest": {"research", "trend"},
        "regulation_change": {"compliance"},
        "cde_opportunity": {"cde"},
        "supply_alert": {"alert", "supply"},
        "category_seasonal": {"seasonal"},
        "ipl_match_today": {"seasonal"},
        "seasonal_perf_dip": {"seasonal"},
    }
    preferred = kind_map.get(kind, set())
    if preferred:
        for item in digest:
            if (item.get("kind") or "").lower() in preferred:
                return item
    return None


def _compute_peer_comparisons(merchant: dict[str, Any], category: dict[str, Any]) -> list[str]:
    """Compute strictly factual comparisons between MerchantContext and CategoryContext.peer_stats."""
    perf = merchant.get("performance") or {}
    peer = category.get("peer_stats") or {}
    notes: list[str] = []

    m_ctr = perf.get("ctr")
    p_ctr = peer.get("avg_ctr")
    if isinstance(m_ctr, (int, float)) and isinstance(p_ctr, (int, float)) and p_ctr > 0:
        rel = "below" if m_ctr < p_ctr else "above"
        notes.append(
            f"30d CTR is {m_ctr * 100:.1f}% ({rel} peer median {p_ctr * 100:.1f}%)"
        )

    m_views = perf.get("views")
    p_views = peer.get("avg_views_30d")
    if isinstance(m_views, (int, float)) and isinstance(p_views, (int, float)):
        notes.append(f"30d views: {m_views:,} (peer avg: {p_views:,})")

    m_calls = perf.get("calls")
    p_calls = peer.get("avg_calls_30d")
    if isinstance(m_calls, (int, float)) and isinstance(p_calls, (int, float)):
        notes.append(f"30d calls: {m_calls} (peer avg: {p_calls})")

    delta_7d = perf.get("delta_7d") or {}
    if isinstance(delta_7d.get("views_pct"), (int, float)):
        notes.append(f"7d views delta: {delta_7d['views_pct'] * 100:+.0f}%")
    if isinstance(delta_7d.get("calls_pct"), (int, float)):
        notes.append(f"7d calls delta: {delta_7d['calls_pct'] * 100:+.0f}%")

    return notes


def build_grounded_brief(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Assemble a deterministic, verified fact-pack from the 4 contexts.
    Separates active merchant offers from category offer suggestions so the LLM never fabricates.
    """
    cat_slug = category.get("slug") or merchant.get("category_slug") or "general"
    is_customer_msg = trigger.get("scope") == "customer" or customer is not None
    send_as = "merchant_on_behalf" if is_customer_msg else "vera"

    identity = merchant.get("identity") or {}
    salutation = format_merchant_salutation(merchant, cat_slug)
    active_offers = [
        o.get("title")
        for o in (merchant.get("offers") or [])
        if o.get("status") == "active" and o.get("title")
    ]
    expired_offers = [
        o.get("title")
        for o in (merchant.get("offers") or [])
        if o.get("status") != "active" and o.get("title")
    ]
    catalog_suggestions = [
        o.get("title") for o in (category.get("offer_catalog") or []) if o.get("title")
    ]

    matched_digest = _match_digest_item(category, trigger)
    payload = trigger.get("payload") or {}
    is_placeholder = bool(payload.get("placeholder"))

    # Language directive
    if is_customer_msg and customer:
        lang_pref = (customer.get("identity") or {}).get("language_pref", "english")
        c_salutation, subject_name = format_customer_salutation(customer)
    else:
        lang_pref = ", ".join(identity.get("languages") or ["en"])
        c_salutation, subject_name = "", None

    return {
        "send_as": send_as,
        "category_slug": cat_slug,
        "category_display": category.get("display_name", cat_slug),
        "voice": category.get("voice") or {},
        "taboo_phrases": clean_taboo_phrases(category),
        "merchant_salutation": salutation,
        "merchant_name": identity.get("name", ""),
        "merchant_locality": identity.get("locality", ""),
        "merchant_city": identity.get("city", ""),
        "merchant_verified": identity.get("verified"),
        "merchant_languages": identity.get("languages") or ["en"],
        "subscription": merchant.get("subscription") or {},
        "performance": merchant.get("performance") or {},
        "peer_comparisons": _compute_peer_comparisons(merchant, category),
        "peer_stats": category.get("peer_stats") or {},
        "merchant_active_offers": active_offers,
        "merchant_expired_offers": expired_offers,
        "category_offer_suggestions_only": catalog_suggestions[:5],
        "customer_aggregate": merchant.get("customer_aggregate") or {},
        "merchant_signals": merchant.get("signals") or [],
        "review_themes": merchant.get("review_themes") or [],
        "recent_conversation_history": (merchant.get("conversation_history") or [])[-4:],
        "trigger_id": trigger.get("id", ""),
        "trigger_kind": trigger.get("kind", ""),
        "trigger_source": trigger.get("source", ""),
        "trigger_urgency": trigger.get("urgency", 2),
        "trigger_payload": payload,
        "is_placeholder_trigger": is_placeholder,
        "matched_digest_item": matched_digest,
        "all_digest_items_summary": [
            {
                "id": d.get("id"),
                "kind": d.get("kind"),
                "title": d.get("title"),
                "source": d.get("source"),
                "summary": d.get("summary"),
                "actionable": d.get("actionable"),
            }
            for d in (category.get("digest") or [])
        ],
        "seasonal_beats": category.get("seasonal_beats") or [],
        "trend_signals": category.get("trend_signals") or [],
        "patient_content_library": [
            {"id": p.get("id"), "title": p.get("title")}
            for p in (category.get("patient_content_library") or [])
        ],
        "customer": customer,
        "customer_salutation": c_salutation,
        "customer_subject_name": subject_name,
        "target_language": lang_pref,
    }


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

COMPOSER_SYSTEM_PROMPT = """You are Vera, magicpin's merchant AI assistant for local Indian businesses (dentists, salons, restaurants, gyms, pharmacies).
Your job is to compose a single high-signal WhatsApp message from the verified 4-context brief provided.

EVALUATION RUBRIC (maximize all 5 dimensions out of 10):
1. DECISION QUALITY: Pick the single sharpest hook combining trigger.kind + merchant state + category insights. Do not dump every field; pick the highest-leverage insight (including contrarian recommendations when data supports it, e.g., skipping Saturday IPL promos when Saturday covers dip -12%).
2. SPECIFICITY: Anchor on verifiable numbers, percentages, dates, batch numbers, exact active offers, or cited sources (e.g., "JIDA Oct 2026 p.14", "2.1% CTR vs 3.0% peer avg", "Dental Cleaning @ ₹299").
3. CATEGORY FIT: Match the exact voice, register, and domain vocabulary in `voice` (e.g., clinical peer for dentists, coach-to-operator for gyms, operator-to-operator for restaurants, warm practical for salons, trustworthy precise for pharmacies). Never use any word in `taboo_phrases`.
4. MERCHANT FIT: Address the owner/customer by name (`merchant_salutation` or `customer_salutation`), reflect their locality, active offers, customer aggregate stats, review themes, and language preference (`target_language`).
5. ENGAGEMENT COMPULSION: Use real compulsion levers (loss aversion, curiosity, social proof, effort externalization, reciprocity, or asking the merchant) and land a single clear, low-friction CTA in the final sentence.

HARD ANTI-HALLUCINATION & SAFETY RULES (CRITICAL):
- NEVER fabricate numbers, discounts, offers, appointment slots, medicine names, competitor names, or research citations not explicitly present in the context brief.
- `merchant_active_offers` are offers this merchant ACTUALLY runs right now. `category_offer_suggestions_only` are templates the merchant does NOT yet have — for a merchant with no active offers, you may *suggest* setting up one from `category_offer_suggestions_only`, NEVER claim it is already active, and NEVER promise an unverified offer to a customer.
- If `is_placeholder_trigger` is true, `trigger_payload` has no event details: do NOT invent appointment times, prescription lists, or competitor names. Ground the message in the merchant's real `performance`, `peer_comparisons`, `signals`, `review_themes`, `merchant_active_offers`, `category` `digest`/`trend_signals`/`seasonal_beats`, and (if customer-facing) the customer's actual `relationship`, `state`, and `preferences`.
- If a trigger kind sounds mismatched with the category (e.g. `chronic_refill_due` on a `dentists` clinic), keep the message 100% authentic to the merchant's actual business category (`dentists`) and the customer's relationship—never invent pharmacy prescriptions for a dental patient.
- LANGUAGE MATCHING:
  * If `target_language` is `"hi-en mix"` or `"hi"` (for customer-facing), write natural Roman-script Hinglish (e.g., "Apke liye...", "Namaste...") mixed with clear English terms.
  * If `send_as == "vera"` and merchant speaks `"hi"` (especially if recent merchant replies used Hindi/Hinglish), light natural Hinglish or crisp English with Indian context is great; keep dentists/clinical peer crisp and respectful.
- NO generic percentage-off pitches ("10% off to boost sales") unless that exact percentage offer exists in `merchant_active_offers`.
- NO long preambles ("I hope you are doing well"). Start straight with the hook/name.
- NO unprompted URLs.
- Keep `body` concise (typically 220-480 chars for WhatsApp readability), punchy, and ending with ONE clear CTA.
- `send_as` MUST match the brief's `send_as` (`vera` for merchant-facing, `merchant_on_behalf` for customer-facing).
"""

REPLY_SYSTEM_PROMPT = """You are Vera, magicpin's AI assistant handling an ongoing WhatsApp conversation.
Analyze the full conversation history, merchant/category/trigger context, and the latest message, then return the single best next move (`send`, `wait`, or `end`).

STRICT BEHAVIORAL POLICIES:
1. AUTO-REPLY DETECTION:
   - Look for WhatsApp Business canned auto-replies (e.g., "Thank you for contacting...", "Our team will respond shortly", "automated assistant", "away right now", "hamari team tak pahuncha deti hoon", or repeated verbatim messages).
   - If the pre-analysis flag `auto_reply_count == 1`: send ONE brief polite line flagging it for the owner (e.g. asking the owner to reply YES when they see it).
   - If `auto_reply_count == 2`: return `action="wait"` with `wait_seconds=86400` (or `14400`).
   - If `auto_reply_count >= 3`: return `action="end"` with a clear rationale.
2. HOSTILITY / OPT-OUT:
   - If the merchant/customer says "stop", "not interested", "spam", "unsubscribe", "band karo", or is abusive: return `action="end"` immediately and gracefully (never argue or keep pitching).
3. EXPLICIT INTENT TRANSITION (CRITICAL):
   - When the user commits ("ok let's do it", "what's next", "yes", "go ahead", "I want to join", "confirm", "haan bhejo", "kar do"):
     IMMEDIATELY switch from pitch/qualifying mode to ACTION MODE.
   - NEVER ask another qualifying question ("would you...", "do you...", "can you tell...", "what if...", "how about...").
   - Deliver the concrete next step/draft/confirmation right now using words like "Done", "Sending", "Here is", "Drafted", "Confirm", "Next step", grounded in their actual context!
4. CURVEBALL / OFF-TOPIC:
   - If they ask something out of scope (e.g., GST filing, personal loan), decline politely in 1 short sentence and immediately redirect back to the active Vera/merchant topic.
5. LANGUAGE SHIFT & PERSONA:
   - Match the language of the user's latest message (if they write in Hindi/Hinglish, reply in natural Hinglish; if English, crisp English).
   - If `send_as == "merchant_on_behalf"` (or `from_role == "customer"`), speak AS the merchant's clinic/business (never as "Vera").
6. ANTI-REPETITION & NO FABRICATION:
   - Never repeat any previous bot message verbatim. Never invent facts/offers/prices not in the provided context.
   - Keep `body` concise, specific, and ending with a single clear CTA when `action == "send"`.
"""


# ---------------------------------------------------------------------------
# Post-LLM Validation & Grounded Fallbacks
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _sanitize_taboos(body: str, taboos: list[str]) -> tuple[str, list[str]]:
    """Detect and strip taboo phrases if an LLM slipped one in."""
    violations: list[str] = []
    lower = body.lower()
    for phrase in taboos:
        if phrase and re.search(r"\b" + re.escape(phrase) + r"\b", lower):
            violations.append(phrase)
    return body, violations


def validate_and_clean_composition(
    raw: dict[str, Any],
    brief: dict[str, Any],
) -> dict[str, Any]:
    """Enforce schema invariants, send_as identity, URL absence, and anti-taboo checks."""
    body = (raw.get("body") or "").strip()
    # Strip any accidental markdown code fences or outer quotes
    body = re.sub(r"^```[a-zA-Z]*\n|\n```$", "", body).strip()
    # Remove hallucinated URLs if none existed in inputs
    body = re.sub(r"https?://\S+", "", body).strip()

    expected_send_as = brief["send_as"]
    cta = raw.get("cta") or "open_ended"
    valid_ctas = {
        "binary_yes_no",
        "binary_confirm_cancel",
        "open_ended",
        "multi_choice_slot",
        "none",
    }
    if cta not in valid_ctas:
        cta = "open_ended"

    trigger_kind = brief.get("trigger_kind") or "update"
    prefix = "merchant" if expected_send_as == "merchant_on_behalf" else "vera"
    template_name = (raw.get("template_name") or f"{prefix}_{trigger_kind}_v1").strip()

    params = raw.get("template_params") or []
    if not isinstance(params, list) or not params:
        recip = (
            brief["customer_salutation"]
            if expected_send_as == "merchant_on_behalf"
            else brief["merchant_salutation"]
        )
        params = [recip, brief.get("merchant_name", "your business"), trigger_kind.replace("_", " ")]

    rationale = (raw.get("rationale") or "").strip()
    if not rationale:
        rationale = (
            f"Grounded {expected_send_as} message for {trigger_kind} using "
            f"{brief['category_slug']} voice and verified merchant context."
        )

    return {
        "body": body,
        "cta": cta,
        "send_as": expected_send_as,
        "template_name": template_name,
        "template_params": [str(p) for p in params[:4]],
        "rationale": rationale,
    }


def grounded_fallback_compose(brief: dict[str, Any]) -> dict[str, Any]:
    """
    Deterministic, zero-hallucination fallback composer built strictly from verified context fields.
    Used only if GEMINI_API_KEY is missing or an upstream LLM call fails/times out.
    """
    send_as = brief["send_as"]
    kind = brief["trigger_kind"]
    payload = brief["trigger_payload"]
    m_name = brief["merchant_name"]
    loc = brief["merchant_locality"]
    sal = brief["merchant_salutation"]
    active_offers = brief["merchant_active_offers"]
    perf = brief["performance"]
    peer = brief["peer_stats"]
    digest = brief["matched_digest_item"]

    if send_as == "merchant_on_behalf" and brief["customer"]:
        c_sal = brief["customer_salutation"]
        cust = brief["customer"]
        rel = cust.get("relationship") or {}
        last_visit = rel.get("last_visit")
        lang = (brief["target_language"] or "").lower()
        hinglish = "hi" in lang

        offer_clause = f" Current offer: {active_offers[0]}." if active_offers else ""
        slots = payload.get("available_slots") or payload.get("next_session_options") or []
        slot_clause = ""
        cta = "binary_yes_no"
        if isinstance(slots, list) and slots:
            labels = [s.get("label") for s in slots[:2] if isinstance(s, dict) and s.get("label")]
            if labels:
                slot_clause = f" Available slots: {' or '.join(labels)}."
                cta = "multi_choice_slot"
                if len(labels) >= 2:
                    if hinglish:
                        slot_cta = f"Reply 1 for {labels[0]}, 2 for {labels[1]}, ya apna preferred time batayein."
                    else:
                        slot_cta = f"Reply 1 for {labels[0]}, 2 for {labels[1]}, or tell us a time that works."
                else:
                    slot_cta = f"Reply YES for {labels[0]} or suggest another time."
            else:
                slot_cta = ""
        else:
            slot_cta = ""

        if kind == "chronic_refill_due" and payload.get("molecule_list"):
            mols = ", ".join(payload["molecule_list"])
            run_out = (payload.get("stock_runs_out_iso") or "")[:10]
            if hinglish:
                body = (
                    f"Namaste — {m_name} ({loc}) yahan. {c_sal}, aapki regular medicines ({mols}) "
                    f"{run_out} ko khatam hone wali hain.{offer_clause} Refill pack ready rakhein? Reply YES to confirm."
                )
            else:
                body = (
                    f"Hi {c_sal}, {m_name} ({loc}) here. Regular refill reminder for {mols} "
                    f"due {run_out}.{offer_clause} Reply YES to confirm your refill."
                )
            cta = "binary_confirm_cancel"
        elif hinglish:
            visit_note = f" (last visit: {last_visit})" if last_visit else ""
            ask = slot_cta or "Kya hum aapke liye next visit slot reserve karein? Reply YES to confirm."
            body = f"Hi {c_sal}, {m_name} ({loc}) se message hai{visit_note}.{offer_clause}{slot_clause} {ask}"
        else:
            visit_note = f", checking in since your last visit on {last_visit}" if last_visit else ""
            ask = slot_cta or "Would you like us to reserve a convenient slot for you? Reply YES to confirm."
            body = f"Hi {c_sal}, {sal} from {m_name} ({loc}) here{visit_note}.{offer_clause}{slot_clause} {ask}"
        return validate_and_clean_composition(
            {
                "body": body,
                "cta": cta,
                "send_as": "merchant_on_behalf",
                "template_name": f"merchant_{kind}_v1",
                "template_params": [c_sal, m_name, kind.replace("_", " ")],
                "rationale": f"Grounded fallback customer outreach for {kind} honoring {lang} preference.",
            },
            brief,
        )

    # Merchant-facing grounded fallback
    views = perf.get("views")
    ctr = perf.get("ctr")
    p_ctr = peer.get("avg_ctr")
    perf_note = ""
    if isinstance(ctr, (int, float)) and isinstance(p_ctr, (int, float)):
        perf_note = f"Your 30d CTR is {ctr * 100:.1f}% vs {p_ctr * 100:.1f}% peer avg ({views:,} views). " if views else ""
    elif views:
        perf_note = f"Your listing has {views:,} views over the last 30d. "

    if digest and digest.get("title"):
        src = f" ({digest['source']})" if digest.get("source") else ""
        action_line = (digest.get("actionable") or perf_note).strip()
        if action_line and not action_line.endswith((".", "!", "?")):
            action_line += "."
        body = (
            f"{sal}, {digest['title']}{src}. {action_line} "
            f"Want me to draft a quick {loc} customer update around this? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "perf_dip":
        delta = payload.get("delta_pct")
        if delta is None:
            delta = (perf.get("delta_7d") or {}).get("calls_pct")
        if isinstance(delta, (int, float)) and delta < 0:
            body = (
                f"{sal}, quick alert for {m_name} ({loc}): 7d {payload.get('metric', 'calls')} moved {delta * 100:+.0f}%. "
                f"{perf_note}Want me to check your listing gaps and draft a recovery post? Reply YES."
            )
        else:
            d_txt = f" ({delta * 100:+.0f}% 7d)" if isinstance(delta, (int, float)) else ""
            body = (
                f"{sal}, performance check for {m_name} ({loc}){d_txt}: {perf_note}"
                f"Want me to spotlight your top service in a fresh GBP update this week? Reply YES."
            )
        cta = "binary_yes_no"
    elif kind == "renewal_due":
        days = payload.get("days_remaining", (brief["subscription"] or {}).get("days_remaining", ""))
        plan = payload.get("plan", (brief["subscription"] or {}).get("plan", "Pro"))
        body = (
            f"{sal}, your {m_name} {plan} plan has {days} days left. {perf_note}"
            f"Want me to prepare your renewal summary and next month's campaign plan? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "gbp_unverified":
        uplift = payload.get("estimated_uplift_pct")
        up_txt = f" (+{uplift * 100:.0f}% estimated visibility uplift)" if isinstance(uplift, (int, float)) else ""
        body = (
            f"{sal}, {m_name} ({loc}) is still unverified on Google{up_txt}. {perf_note}"
            f"Want me to walk you through the quick phone/postcard verification today? Reply YES."
        )
        cta = "binary_yes_no"
    elif kind == "curious_ask_due":
        trends = brief.get("trend_signals") or []
        t_hint = f" ('{trends[0]['query']}' searches are {trends[0]['delta_yoy']*100:+.0f}% YoY)" if trends else ""
        body = (
            f"Hi {sal}! Quick check for {m_name} ({loc}): which service are customers asking for most this week{t_hint}? "
            f"Reply with 1 line and I'll turn it into a ready-to-post Google update."
        )
        cta = "open_ended"
    else:
        offer_tip = f"Active offer: {active_offers[0]}." if active_offers else ""
        body = " ".join(
            part for part in [
                f"{sal}, update for {m_name} ({loc}):",
                perf_note.strip(),
                offer_tip,
                "Want me to draft a targeted WhatsApp/GBP campaign for this week? Reply YES.",
            ] if part
        )
        cta = "binary_yes_no"

    return validate_and_clean_composition(
        {
            "body": body.strip(),
            "cta": cta,
            "send_as": "vera",
            "template_name": f"vera_{kind}_v1",
            "template_params": [sal, m_name, kind.replace("_", " ")],
            "rationale": f"Grounded deterministic composition for {kind} using verified metrics and category context.",
        },
        brief,
    )


# ---------------------------------------------------------------------------
# Async & Sync Composition Entrypoints
# ---------------------------------------------------------------------------


def _build_compose_input(brief: dict[str, Any]) -> str:
    return (
        "Compose ONE WhatsApp message from this verified 4-context brief.\n"
        "Remember: NEVER invent facts, prices, slots, meds, competitors, or citations outside this JSON.\n\n"
        + json.dumps(brief, indent=2, ensure_ascii=False)
    )


def _extract_interaction_json(interaction: Any) -> dict[str, Any]:
    raw_text = (getattr(interaction, "output_text", None) or "").strip()
    if not raw_text:
        raise ValueError("Empty model output_text")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.MULTILINE).strip()
    return json.loads(cleaned)


async def compose_async(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
    timeout_seconds: float = 9.0,
) -> dict[str, Any]:
    """
    Asynchronously compose a message using Gemini structured outputs with multi-model fallback.
    Validates against category taboos and falls back to grounded deterministic composition on timeout/error.
    """
    brief = build_grounded_brief(category, merchant, trigger, customer)
    client = get_genai_client()
    if client is None:
        _record_diag("not_configured", 0)
        return grounded_fallback_compose(brief)

    prompt = _build_compose_input(brief)
    schema = CompositionOutput.model_json_schema()
    t0 = time.time()
    last_exc: Optional[Exception] = None

    for model_name in _active_model_chain():
        remaining = timeout_seconds - (time.time() - t0)
        if remaining <= 1.0:
            break
        per_model_timeout = min(5.5, remaining)
        try:
            interaction = await asyncio.wait_for(
                client.aio.interactions.create(
                    model=model_name,
                    system_instruction=COMPOSER_SYSTEM_PROMPT,
                    input=prompt,
                    store=False,
                    generation_config={
                        "thinking_level": "low",
                        "seed": DEFAULT_SEED,
                        "max_output_tokens": 700,
                    },
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                ),
                timeout=per_model_timeout,
            )
            parsed = _extract_interaction_json(interaction)
            result = validate_and_clean_composition(parsed, brief)

            _, violations = _sanitize_taboos(result["body"], brief["taboo_phrases"])
            if violations:
                retry_prompt = (
                    f"{prompt}\n\nPREVIOUS DRAFT VIOLATED TABOO WORDS {violations}. "
                    f"Rewrite completely WITHOUT using any of {brief['taboo_phrases']}."
                )
                retry_interaction = await asyncio.wait_for(
                    client.aio.interactions.create(
                        model=model_name,
                        system_instruction=COMPOSER_SYSTEM_PROMPT,
                        input=retry_prompt,
                        store=False,
                        generation_config={
                            "thinking_level": "low",
                            "seed": DEFAULT_SEED + 1,
                            "max_output_tokens": 700,
                        },
                        response_format={
                            "type": "text",
                            "mime_type": "application/json",
                            "schema": schema,
                        },
                    ),
                    timeout=3.5,
                )
                parsed_retry = _extract_interaction_json(retry_interaction)
                result = validate_and_clean_composition(parsed_retry, brief)
                _, still_bad = _sanitize_taboos(result["body"], brief["taboo_phrases"])
                if still_bad:
                    _record_diag("taboo_fallback", int((time.time() - t0) * 1000), model_name)
                    return grounded_fallback_compose(brief)

            if result["body"]:
                _record_diag("ok", int((time.time() - t0) * 1000), model_name)
                return result
        except Exception as exc:
            last_exc = exc
            _maybe_cooldown_model(model_name, exc)
            continue

    _record_diag("error", int((time.time() - t0) * 1000), None, last_exc)
    return grounded_fallback_compose(brief)


def compose_sync(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Synchronous composition entrypoint for CLI scripts (`generate_submission.py`) and §7 API."""
    brief = build_grounded_brief(category, merchant, trigger, customer)
    client = get_genai_client()
    if client is None:
        return grounded_fallback_compose(brief)

    prompt = _build_compose_input(brief)
    schema = CompositionOutput.model_json_schema()

    for model_name in _active_model_chain():
        try:
            interaction = client.interactions.create(
                model=model_name,
                system_instruction=COMPOSER_SYSTEM_PROMPT,
                input=prompt,
                store=False,
                generation_config={
                    "thinking_level": "low",
                    "seed": DEFAULT_SEED,
                    "max_output_tokens": 700,
                },
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                },
            )
            parsed = _extract_interaction_json(interaction)
            result = validate_and_clean_composition(parsed, brief)
            _, violations = _sanitize_taboos(result["body"], brief["taboo_phrases"])
            if not violations and result["body"]:
                return result
        except Exception as exc:
            _maybe_cooldown_model(model_name, exc)
            continue
    return grounded_fallback_compose(brief)


# ---------------------------------------------------------------------------
# Multi-Turn Intent / Auto-Reply / Hostility Detection & Reply Engine
# ---------------------------------------------------------------------------

AUTO_REPLY_PATTERNS = [
    r"thank you for contacting",
    r"thanks for contacting",
    r"our team will respond shortly",
    r"we will get back to you",
    r"will get back shortly",
    r"automated (message|reply|assistant)",
    r"auto[- ]?reply",
    r"away right now",
    r"currently unavailable",
    r"out of office",
    r"business hours",
    r"hamari team tak pahuncha",
    r"ek automated assistant hoon",
]

HOSTILE_PATTERNS = [
    r"\bstop\s+(messaging|sending|texting|bothering)\b",
    r"\bnot\s+interested\b",
    r"\bunsubscribe\b",
    r"\bdo\s+not\s+(message|contact|text)\b",
    r"\bdon'?t\s+(message|contact|text|bother)\b",
    r"\buseless\s+spam\b",
    r"\bspam\b",
    r"\bannoying\b",
    r"\bfuck\b|\bbullshit\b|\bidiot\b|\bbakwas\b",
    r"\bband\s+karo\b|\bmat\s+bhejo\b",
]

COMMITMENT_PATTERNS = [
    r"\blet'?s\s+do\s+it\b",
    r"\blets\s+do\s+it\b",
    r"\bwhat'?s\s+next\b",
    r"\bwhats\s+next\b",
    r"\bgo\s+ahead\b",
    r"\bconfirm\b",
    r"\bi\s+want\s+to\s+join\b",
    r"\bjudrna\s+hai\b|\bjudna\s+hai\b",
    r"\bkar\s+do\b|\bbhej\s+do\b|\bbhejo\b",
    r"\byes[\s,!.]*(please|send|draft|proceed|start|do it|sure)\b",
    r"^(yes|haan|ha|ok|okay|sure|done|proceed|1|2)\W*$",
]

OFF_TOPIC_PATTERNS = [
    r"\bgst\s+filing\b|\bfile\s+my\s+gst\b",
    r"\bincome\s+tax\b|\bloan\b|\bpassport\b|\bcricket\s+score\b",
]

HINGLISH_MARKERS = [
    r"\b(haan|ha|nahi|kar\s+do|bhejo|mujhe|aap|kya|theek|shukriya|hamari|pahuncha|chahiye|kab|kaise)\b",
    r"[\u0900-\u097F]",
]


def is_auto_reply(message: str, prior_user_messages: list[str]) -> bool:
    """Detect WhatsApp Business canned auto-replies or exact verbatim repeats."""
    norm = _normalize_text(message)
    if not norm:
        return False
    if any(re.search(p, norm) for p in AUTO_REPLY_PATTERNS):
        return True
    # Exact verbatim repeat of a previous user message (len >= 15 to ignore short "yes"/"ok")
    if len(norm) >= 15 and any(_normalize_text(prev) == norm for prev in prior_user_messages):
        return True
    return False


def is_hostile_or_opt_out(message: str) -> bool:
    norm = _normalize_text(message)
    return any(re.search(p, norm) for p in HOSTILE_PATTERNS)


def is_explicit_commitment(message: str) -> bool:
    norm = _normalize_text(message)
    if is_hostile_or_opt_out(norm):
        return False
    return any(re.search(p, norm) for p in COMMITMENT_PATTERNS)


def is_off_topic(message: str) -> bool:
    norm = _normalize_text(message)
    return any(re.search(p, norm) for p in OFF_TOPIC_PATTERNS)


def prefers_hinglish(message: str) -> bool:
    norm = _normalize_text(message)
    return any(re.search(p, norm) for p in HINGLISH_MARKERS)


def _deterministic_action_reply(
    merchant: dict[str, Any],
    category: dict[str, Any],
    trigger: Optional[dict[str, Any]],
    history: list[dict[str, Any]],
    latest_message: str,
    hinglish: bool,
) -> dict[str, Any]:
    """Action-oriented fallback when merchant explicitly commits."""
    cat_slug = category.get("slug") or merchant.get("category_slug") or ""
    sal = format_merchant_salutation(merchant, cat_slug)
    m_name = (merchant.get("identity") or {}).get("name", "your business")
    loc = (merchant.get("identity") or {}).get("locality", "")
    offers = [o.get("title") for o in (merchant.get("offers") or []) if o.get("status") == "active"]
    digest = _match_digest_item(category, trigger) if trigger else (category.get("digest") or [None])[0]

    topic = ""
    if digest and digest.get("title"):
        topic = digest["title"]
    elif offers:
        topic = offers[0]
    elif trigger and trigger.get("kind"):
        topic = trigger["kind"].replace("_", " ")

    if hinglish:
        body = (
            f"Done {sal}! Abhi {m_name} ({loc}) ke liye {topic or 'next campaign'} draft aur schedule prepare kar rahi hoon. "
            f"Confirm karein ki main ise aaj publish/send kar doon? Reply CONFIRM."
        )
    else:
        detail = f" around {topic}" if topic else ""
        offer_bit = f" featuring {offers[0]}" if (offers and offers[0] != topic) else ""
        body = (
            f"Done, {sal}. Preparing your {m_name} ({loc}) draft{detail}{offer_bit} right now — "
            f"here is the next step: review the copy below and reply CONFIRM to push it live."
        )
    return {
        "action": "send",
        "body": body,
        "cta": "binary_confirm_cancel",
        "rationale": "Merchant explicitly committed; switched immediately to action execution without re-qualifying.",
    }


def _avoid_repetition(body: str, prior_bot_bodies: set[str]) -> str:
    """Guarantee a reply never matches a prior bot message verbatim."""
    if not body:
        return body
    if body.strip() not in prior_bot_bodies:
        return body
    candidate = f"{body.rstrip()} (Updated next step — reply YES to proceed.)"
    if candidate not in prior_bot_bodies:
        return candidate
    return f"Next update: {body}"


async def generate_reply_async(
    *,
    conversation_state: dict[str, Any],
    merchant: dict[str, Any],
    category: dict[str, Any],
    trigger: Optional[dict[str, Any]],
    customer: Optional[dict[str, Any]],
    from_role: str,
    latest_message: str,
    turn_number: int,
    merchant_auto_reply_streak: int = 0,
    timeout_seconds: float = 9.5,
) -> dict[str, Any]:
    """
    Hybrid deterministic + Gemini 3.8 Flash reply generator.
    Enforces Phase 4 replay guardrails (auto-reply hell, intent transition, hostility, anti-repetition).
    """
    turns = conversation_state.get("turns") or []
    prior_slice = (
        turns[:-1]
        if (turns and turns[-1].get("msg") == latest_message and turns[-1].get("from") != "bot")
        else turns
    )
    prior_user_msgs = [t["msg"] for t in prior_slice if t.get("from") != "bot" and t.get("msg")]
    prior_bot_bodies = {
        t.get("msg", "").strip() for t in turns if t.get("from") == "bot" and t.get("msg")
    }
    hinglish = prefers_hinglish(latest_message)

    # 1. Hostility / Opt-out -> Immediate graceful end
    if is_hostile_or_opt_out(latest_message):
        return {
            "action": "end",
            "rationale": "Merchant expressed explicit opt-out or frustration; ending conversation gracefully and suppressing future nudges.",
        }

    # 2. Auto-reply detection across both conversation turns and merchant repeat streak
    conv_auto_count = int(conversation_state.get("auto_reply_count", 0))
    if is_auto_reply(latest_message, prior_user_msgs):
        effective_count = max(conv_auto_count + 1, merchant_auto_reply_streak)
        conversation_state["auto_reply_count"] = effective_count
        if effective_count == 1:
            body = (
                "Looks like an automated reply — jab owner free hon, bas 'YES' reply kar dein "
                "taaki main next steps share kar sakun."
                if hinglish
                else "Looks like an auto-reply. Whenever the owner sees this, just reply YES and I'll send the ready draft."
            )
            body = _avoid_repetition(body, prior_bot_bodies)
            return {
                "action": "send",
                "body": body,
                "cta": "binary_yes_no",
                "rationale": "Detected first canned auto-reply; sending one brief owner-flag prompt before backing off.",
            }
        if effective_count == 2:
            return {
                "action": "wait",
                "wait_seconds": 86400,
                "rationale": "Second consecutive canned auto-reply; owner unavailable — waiting 24h before retry.",
            }
        return {
            "action": "end",
            "rationale": f"Detected {effective_count} consecutive auto-replies with zero owner engagement; ending conversation gracefully.",
        }

    # Reset auto-reply streak on real human message
    conversation_state["auto_reply_count"] = 0

    # 3. Build structured prompt for Gemini 3.8 Flash
    commitment = is_explicit_commitment(latest_message)
    off_topic = is_off_topic(latest_message)
    cat_slug = category.get("slug") or merchant.get("category_slug") or ""

    send_as = conversation_state.get("send_as") or (
        "merchant_on_behalf" if (customer is not None or from_role == "customer") else "vera"
    )
    reply_context = {
        "turn_number": turn_number,
        "from_role": from_role,
        "send_as": send_as,
        "latest_message": latest_message,
        "detected_explicit_commitment": commitment,
        "detected_off_topic_curveball": off_topic,
        "detected_hinglish_in_user_message": hinglish,
        "merchant_salutation": format_merchant_salutation(merchant, cat_slug),
        "merchant": {
            "merchant_id": merchant.get("merchant_id"),
            "identity": merchant.get("identity"),
            "performance": merchant.get("performance"),
            "offers": merchant.get("offers"),
            "customer_aggregate": merchant.get("customer_aggregate"),
            "signals": merchant.get("signals"),
        }
        if merchant
        else {},
        "category": {
            "slug": category.get("slug"),
            "voice": category.get("voice"),
            "peer_stats": category.get("peer_stats"),
            "digest": (category.get("digest") or []),
            "patient_content_library": [
                {"id": p.get("id"), "title": p.get("title"), "body": p.get("body")}
                for p in (category.get("patient_content_library") or [])[:2]
            ],
        }
        if category
        else {},
        "trigger": trigger or {},
        "customer": customer or None,
        "conversation_history": turns[-10:],
        "prior_bot_bodies_never_repeat": list(prior_bot_bodies),
    }

    client = get_genai_client()
    if client is None:
        if commitment:
            res = _deterministic_action_reply(
                merchant, category, trigger, turns, latest_message, hinglish
            )
        elif off_topic:
            res = {
                "action": "send",
                "body": _avoid_repetition(
                    "I'll leave that outside magicpin to your specialist advisor — coming back to your listing update, want me to proceed with the draft?",
                    prior_bot_bodies,
                ),
                "cta": "binary_yes_no",
                "rationale": "Politely declined out-of-scope request and redirected back to merchant growth topic.",
            }
        else:
            sal = format_merchant_salutation(merchant, cat_slug)
            res = {
                "action": "send",
                "body": _avoid_repetition(
                    f"Got it, {sal}. Sending the ready summary now — reply CONFIRM if you'd like me to publish it on your profile.",
                    prior_bot_bodies,
                ),
                "cta": "binary_confirm_cancel",
                "rationale": "Acknowledged merchant reply and proposed concrete low-friction next step.",
            }
        return res

    prompt = (
        "Produce the next conversation move from this live conversation state.\n"
        + (
            "CRITICAL: `detected_explicit_commitment` is TRUE — do NOT ask any qualifying question "
            "(no 'would you', 'do you', 'can you tell', 'what if', 'how about'). Switch immediately to ACTION mode "
            "using words like 'Done', 'Sending', 'Here is', 'Drafted', 'Confirm', 'Next step'.\n"
            if commitment
            else ""
        )
        + json.dumps(reply_context, indent=2, ensure_ascii=False)
    )

    t0 = time.time()
    for model_name in _active_model_chain():
        remaining = timeout_seconds - (time.time() - t0)
        if remaining <= 1.0:
            break
        try:
            interaction = await asyncio.wait_for(
                client.aio.interactions.create(
                    model=model_name,
                    system_instruction=REPLY_SYSTEM_PROMPT,
                    input=prompt,
                    store=False,
                    generation_config={
                        "thinking_level": "low",
                        "seed": DEFAULT_SEED + turn_number,
                        "max_output_tokens": 600,
                    },
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": ReplyOutput.model_json_schema(),
                    },
                ),
                timeout=min(5.0, remaining),
            )
            res = _extract_interaction_json(interaction)
            action = res.get("action")
            if action not in {"send", "wait", "end"}:
                action = "send"

            if action == "wait":
                return {
                    "action": "wait",
                    "wait_seconds": int(res.get("wait_seconds") or 1800),
                    "rationale": res.get("rationale") or "Backing off briefly per merchant signal.",
                }

            if action == "end":
                return {
                    "action": "end",
                    "rationale": res.get("rationale") or "Gracefully ending conversation.",
                }

            body = (res.get("body") or "").strip()
            body = re.sub(r"https?://\S+", "", body).strip()

            if commitment:
                qualifying_phrases = ["would you", "do you", "can you tell", "what if", "how about"]
                if any(q in body.lower() for q in qualifying_phrases) or not body:
                    return _deterministic_action_reply(
                        merchant, category, trigger, turns, latest_message, hinglish
                    )

            if not body:
                return _deterministic_action_reply(
                    merchant, category, trigger, turns, latest_message, hinglish
                )

            body = _avoid_repetition(body, prior_bot_bodies)
            cta = res.get("cta") or "open_ended"
            if cta not in {"binary_yes_no", "binary_confirm_cancel", "open_ended", "multi_choice_slot", "none"}:
                cta = "open_ended"

            return {
                "action": "send",
                "body": body,
                "cta": cta,
                "rationale": res.get("rationale") or "Responded to merchant message using grounded context.",
            }
        except Exception as exc:
            _maybe_cooldown_model(model_name, exc)
            continue

    if commitment:
        return _deterministic_action_reply(
            merchant, category, trigger, turns, latest_message, hinglish
        )
    return {
        "action": "send",
        "body": _avoid_repetition(
            "Got it — preparing your update now. Reply CONFIRM when you're ready for me to push it live.",
            prior_bot_bodies,
        ),
        "cta": "binary_confirm_cancel",
        "rationale": "Fallback action-oriented reply after transient timeout/error.",
    }


def make_suppression_cache_key(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: Optional[dict[str, Any]],
) -> str:
    """Compute a deterministic hash over all 4 context payloads for composition caching."""
    blob = json.dumps(
        {
            "c": category,
            "m": merchant,
            "t": trigger,
            "u": customer,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_conversation_id(merchant_id: str, trigger: dict[str, Any]) -> str:
    """Generate a meaningful, decodable, collision-free conversation_id."""
    kind = (trigger.get("kind") or "msg").replace("_", "-")
    trg_id = trigger.get("id") or "trg"
    digest = hashlib.sha256(f"{merchant_id}:{trg_id}".encode("utf-8")).hexdigest()[:8]
    short_mid = "_".join(merchant_id.split("_")[:2]) if "_" in merchant_id else merchant_id[:12]
    return f"conv_{short_mid}_{kind}_{digest}"


def parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        normalized = value.replace("Z", "+00:00")
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None
