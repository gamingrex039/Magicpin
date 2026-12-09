"""Comprehensive automated test suite for the Vera AI Challenge bot."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import bot  # noqa: E402
import composer  # noqa: E402
from conversation_handlers import ConversationState, respond  # noqa: E402


def _load_seed_bundle() -> tuple[dict, dict, dict, dict]:
    ds = REPO_DIR / "dataset"
    dentists = json.loads((ds / "categories" / "dentists.json").read_text(encoding="utf-8"))
    salons = json.loads((ds / "categories" / "salons.json").read_text(encoding="utf-8"))
    merchants = {
        m["merchant_id"]: m
        for m in json.loads((ds / "merchants_seed.json").read_text(encoding="utf-8"))["merchants"]
    }
    customers = {
        c["customer_id"]: c
        for c in json.loads((ds / "customers_seed.json").read_text(encoding="utf-8"))["customers"]
    }
    triggers = {
        t["id"]: t
        for t in json.loads((ds / "triggers_seed.json").read_text(encoding="utf-8"))["triggers"]
    }
    return {"dentists": dentists, "salons": salons}, merchants, customers, triggers


class TestVeraBotEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(bot.app)
        self.client.post("/v1/teardown")
        composer.reset_genai_client()
        self.categories, self.merchants, self.customers, self.triggers = _load_seed_bundle()

    def tearDown(self) -> None:
        self.client.post("/v1/teardown")
        composer.reset_genai_client()

    def test_healthz_and_metadata(self) -> None:
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertEqual(root.json()["status"], "ok")

        h = self.client.get("/v1/healthz")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(
            h.json()["contexts_loaded"],
            {"category": 0, "merchant": 0, "customer": 0, "trigger": 0},
        )

        m = self.client.get("/v1/metadata")
        self.assertEqual(m.status_code, 200)
        data = m.json()
        for key in ("team_name", "team_members", "model", "approach", "contact_email", "version", "submitted_at"):
            self.assertIn(key, data)
        self.assertEqual(data["model"], composer.DEFAULT_MODEL)

    def test_context_idempotency_conflict_and_atomic_bump(self) -> None:
        bad = self.client.post(
            "/v1/context",
            json={
                "scope": "invalid_scope",
                "context_id": "x",
                "version": 1,
                "payload": {},
                "delivered_at": "2026-04-26T10:00:00Z",
            },
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()["reason"], "invalid_scope")

        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        r1 = self.client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": meera["merchant_id"],
                "version": 1,
                "payload": meera,
                "delivered_at": "2026-04-26T10:00:00Z",
            },
        )
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.json()["accepted"])

        r_dup = self.client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": meera["merchant_id"],
                "version": 1,
                "payload": meera,
                "delivered_at": "2026-04-26T10:00:01Z",
            },
        )
        self.assertEqual(r_dup.status_code, 409)
        self.assertFalse(r_dup.json()["accepted"])
        self.assertEqual(r_dup.json()["reason"], "stale_version")

        updated_meera = json.loads(json.dumps(meera))
        updated_meera["performance"]["views"] = 9999
        r2 = self.client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": meera["merchant_id"],
                "version": 2,
                "payload": updated_meera,
                "delivered_at": "2026-04-26T10:30:00Z",
            },
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(
            bot.contexts[("merchant", meera["merchant_id"])]["payload"]["performance"]["views"],
            9999,
        )

    def test_tick_adaptive_injection_and_suppression(self) -> None:
        self.client.post(
            "/v1/context",
            json={
                "scope": "category",
                "context_id": "dentists",
                "version": 1,
                "payload": self.categories["dentists"],
                "delivered_at": "2026-04-26T09:45:00Z",
            },
        )
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        self.client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": meera["merchant_id"],
                "version": 1,
                "payload": meera,
                "delivered_at": "2026-04-26T09:46:00Z",
            },
        )
        trg = self.triggers["trg_001_research_digest_dentists"]
        self.client.post(
            "/v1/context",
            json={
                "scope": "trigger",
                "context_id": trg["id"],
                "version": 1,
                "payload": trg,
                "delivered_at": "2026-04-26T10:32:00Z",
            },
        )

        with patch.object(composer, "get_genai_client", return_value=None):
            t1 = self.client.post(
                "/v1/tick",
                json={"now": "2026-04-26T10:35:00Z", "available_triggers": [trg["id"]]},
            )
            self.assertEqual(t1.status_code, 200)
            actions = t1.json()["actions"]
            self.assertEqual(len(actions), 1)
            act = actions[0]
            self.assertEqual(act["send_as"], "vera")
            self.assertIn("JIDA", act["body"])
            self.assertEqual(act["suppression_key"], trg["suppression_key"])
            self.assertTrue(act["template_params"])

            # Re-ticking same trigger / suppression_key must return 0 actions
            t2 = self.client.post(
                "/v1/tick",
                json={"now": "2026-04-26T10:40:00Z", "available_triggers": [trg["id"]]},
            )
            self.assertEqual(t2.status_code, 200)
            self.assertEqual(t2.json()["actions"], [])

            # Reply WITHOUT merchant_id still resolves conversation & merchant context
            rep = self.client.post(
                "/v1/reply",
                json={
                    "conversation_id": act["conversation_id"],
                    "from_role": "merchant",
                    "message": "Yes please send the abstract",
                    "received_at": "2026-04-26T10:42:00Z",
                    "turn_number": 2,
                },
            )
            self.assertEqual(rep.status_code, 200)
            self.assertEqual(rep.json()["action"], "send")
            self.assertNotEqual(rep.json()["body"], act["body"])

    def test_customer_consent_filtering_and_tick_cap(self) -> None:
        self.client.post(
            "/v1/context",
            json={
                "scope": "category",
                "context_id": "dentists",
                "version": 1,
                "payload": self.categories["dentists"],
                "delivered_at": "2026-04-26T09:45:00Z",
            },
        )
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        self.client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": meera["merchant_id"],
                "version": 1,
                "payload": meera,
                "delivered_at": "2026-04-26T09:46:00Z",
            },
        )
        priya = self.customers["c_001_priya_for_m001"]
        anon = json.loads(json.dumps(self.customers["c_015_anonymous_for_m010"]))
        anon["merchant_id"] = meera["merchant_id"]

        for cust in (priya, anon):
            self.client.post(
                "/v1/context",
                json={
                    "scope": "customer",
                    "context_id": cust["customer_id"],
                    "version": 1,
                    "payload": cust,
                    "delivered_at": "2026-04-26T09:47:00Z",
                },
            )

        trg_priya = self.triggers["trg_003_recall_due_priya"]
        trg_anon = {
            "id": "trg_anon_no_consent",
            "scope": "customer",
            "kind": "recall_due",
            "source": "internal",
            "merchant_id": meera["merchant_id"],
            "customer_id": anon["customer_id"],
            "payload": {"placeholder": True},
            "urgency": 5,
            "suppression_key": "recall:anon",
            "expires_at": "2026-12-30T00:00:00Z",
        }

        all_ids = [trg_anon["id"], trg_priya["id"]]
        self.client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": trg_anon["id"], "version": 1, "payload": trg_anon, "delivered_at": "2026-04-26T10:00:00Z"},
        )
        self.client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": trg_priya["id"], "version": 1, "payload": trg_priya, "delivered_at": "2026-04-26T10:00:00Z"},
        )

        # Also create 24 extra merchant triggers to verify 20-action tick cap
        for i in range(24):
            tid = f"trg_extra_{i:02d}"
            all_ids.append(tid)
            self.client.post(
                "/v1/context",
                json={
                    "scope": "trigger",
                    "context_id": tid,
                    "version": 1,
                    "payload": {
                        "id": tid,
                        "scope": "merchant",
                        "kind": "perf_dip",
                        "source": "internal",
                        "merchant_id": meera["merchant_id"],
                        "customer_id": None,
                        "payload": {"placeholder": True},
                        "urgency": 1 + (i % 5),
                        "suppression_key": f"extra:{i}",
                        "expires_at": "2026-12-30T00:00:00Z",
                    },
                    "delivered_at": "2026-04-26T10:00:00Z",
                },
            )

        with patch.object(composer, "get_genai_client", return_value=None):
            res = self.client.post(
                "/v1/tick",
                json={"now": "2026-04-26T10:35:00Z", "available_triggers": all_ids},
            )
        self.assertEqual(res.status_code, 200)
        actions = res.json()["actions"]
        self.assertEqual(len(actions), 20)
        returned_trgs = {a["trigger_id"] for a in actions}
        self.assertNotIn(trg_anon["id"], returned_trgs)
        self.assertIn(trg_priya["id"], returned_trgs)
        priya_action = next(a for a in actions if a["trigger_id"] == trg_priya["id"])
        self.assertEqual(priya_action["send_as"], "merchant_on_behalf")

    def test_replay_auto_reply_hell_both_patterns(self) -> None:
        mid = "m_001_drmeera_dentist_delhi"
        auto_msg = "Thank you for contacting us! Our team will respond shortly."

        # Pattern 1: judge_simulator style (distinct conv_auto_1..4)
        actions_seen = []
        for i in range(1, 5):
            r = self.client.post(
                "/v1/reply",
                json={
                    "conversation_id": f"conv_auto_{i}",
                    "merchant_id": mid,
                    "customer_id": None,
                    "from_role": "merchant",
                    "message": auto_msg,
                    "received_at": "2026-04-26T10:45:00Z",
                    "turn_number": i + 1,
                },
            )
            self.assertEqual(r.status_code, 200)
            actions_seen.append(r.json()["action"])
        self.assertEqual(actions_seen[:3], ["send", "wait", "end"])

        # Pattern 2: Phase 4 same conversation_id across turns 2, 3, 4
        same_conv_actions = []
        for turn in (2, 3, 4):
            r = self.client.post(
                "/v1/reply",
                json={
                    "conversation_id": "conv_phase4_auto",
                    "merchant_id": mid,
                    "customer_id": None,
                    "from_role": "merchant",
                    "message": auto_msg,
                    "received_at": "2026-04-26T10:45:00Z",
                    "turn_number": turn,
                },
            )
            self.assertEqual(r.status_code, 200)
            same_conv_actions.append(r.json()["action"])
        self.assertEqual(same_conv_actions, ["send", "wait", "end"])

    def test_replay_intent_transition_and_hostile_suppression(self) -> None:
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 1, "payload": self.categories["dentists"], "delivered_at": "2026-04-26T09:00:00Z"},
        )
        self.client.post(
            "/v1/context",
            json={"scope": "merchant", "context_id": meera["merchant_id"], "version": 1, "payload": meera, "delivered_at": "2026-04-26T09:00:00Z"},
        )

        with patch.object(composer, "get_genai_client", return_value=None):
            intent = self.client.post(
                "/v1/reply",
                json={
                    "conversation_id": "conv_intent_1",
                    "merchant_id": meera["merchant_id"],
                    "customer_id": None,
                    "from_role": "merchant",
                    "message": "Ok lets do it. Whats next?",
                    "received_at": "2026-04-26T10:45:00Z",
                    "turn_number": 2,
                },
            )
        self.assertEqual(intent.status_code, 200)
        body_lower = intent.json()["body"].lower()
        self.assertEqual(intent.json()["action"], "send")
        self.assertFalse(any(q in body_lower for q in ("would you", "do you", "can you tell", "what if", "how about")))
        self.assertTrue(any(a in body_lower for a in ("done", "sending", "draft", "here", "confirm", "proceed", "next")))

        # Also verify tick-initiated conversation hostile reply suppresses future merchant ticks
        trg_init = self.triggers["trg_002_compliance_dci_radiograph"]
        self.client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": trg_init["id"], "version": 1, "payload": trg_init, "delivered_at": "2026-04-26T10:50:00Z"},
        )
        with patch.object(composer, "get_genai_client", return_value=None):
            t_init = self.client.post(
                "/v1/tick",
                json={"now": "2026-04-26T10:55:00Z", "available_triggers": [trg_init["id"]]},
            )
        init_cid = t_init.json()["actions"][0]["conversation_id"]
        hostile = self.client.post(
            "/v1/reply",
            json={
                "conversation_id": init_cid,
                "merchant_id": meera["merchant_id"],
                "customer_id": None,
                "from_role": "merchant",
                "message": "Stop messaging me. This is useless spam.",
                "received_at": "2026-04-26T11:00:00Z",
                "turn_number": 2,
            },
        )
        self.assertEqual(hostile.status_code, 200)
        self.assertEqual(hostile.json()["action"], "end")

        # Merchant should now be suppressed on future ticks
        trg = self.triggers["trg_001_research_digest_dentists"]
        self.client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg, "delivered_at": "2026-04-26T11:05:00Z"},
        )
        tick_after = self.client.post(
            "/v1/tick",
            json={"now": "2026-04-26T11:10:00Z", "available_triggers": [trg["id"]]},
        )
        self.assertEqual(tick_after.json()["actions"], [])

    def test_mocked_gemini_interactions_api_and_taboo_guard(self) -> None:
        mock_client = MagicMock()
        good_payload = json.dumps(
            {
                "body": "Dr. Meera, JIDA Oct 2026 (p.14) showed 3-mo fluoride recall cuts caries 38% across 2,100 adults. Want a 2-min summary?",
                "cta": "binary_yes_no",
                "send_as": "vera",
                "template_name": "vera_research_digest_v1",
                "template_params": ["Dr. Meera", "JIDA Oct 2026", "38% lower caries"],
                "rationale": "Cites JIDA p.14 and trial metrics for Dr. Meera's high-risk adult cohort.",
            }
        )
        mock_client.aio.interactions.create = AsyncMock(
            return_value=SimpleNamespace(output_text=good_payload)
        )

        self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 1, "payload": self.categories["dentists"], "delivered_at": "2026-04-26T09:00:00Z"},
        )
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        self.client.post(
            "/v1/context",
            json={"scope": "merchant", "context_id": meera["merchant_id"], "version": 1, "payload": meera, "delivered_at": "2026-04-26T09:00:00Z"},
        )
        trg = self.triggers["trg_001_research_digest_dentists"]
        self.client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg, "delivered_at": "2026-04-26T09:00:00Z"},
        )

        with patch.object(composer, "get_genai_client", return_value=mock_client):
            res = self.client.post(
                "/v1/tick",
                json={"now": "2026-04-26T10:35:00Z", "available_triggers": [trg["id"]]},
            )
        self.assertEqual(res.status_code, 200)
        actions = res.json()["actions"]
        self.assertEqual(len(actions), 1)
        self.assertIn("JIDA Oct 2026", actions[0]["body"])
        mock_client.aio.interactions.create.assert_awaited_once()
        call_kwargs = mock_client.aio.interactions.create.call_args.kwargs
        self.assertEqual(call_kwargs["model"], composer.DEFAULT_MODEL)
        self.assertFalse(call_kwargs["store"])
        self.assertEqual(call_kwargs["generation_config"]["thinking_level"], "low")
        self.assertIn("seed", call_kwargs["generation_config"])

    def test_all_30_canonical_pairs_grounded_fallback_and_respond_handler(self) -> None:
        exp_dir = REPO_DIR / "dataset" / "expanded"
        pairs = json.loads((exp_dir / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]
        self.assertEqual(len(pairs), 30)

        with patch.object(composer, "get_genai_client", return_value=None):
            for pair in pairs:
                trg = json.loads((exp_dir / "triggers" / f"{pair['trigger_id']}.json").read_text(encoding="utf-8"))
                merch = json.loads((exp_dir / "merchants" / f"{pair['merchant_id']}.json").read_text(encoding="utf-8"))
                cat = json.loads((exp_dir / "categories" / f"{merch['category_slug']}.json").read_text(encoding="utf-8"))
                cust = (
                    json.loads((exp_dir / "customers" / f"{pair['customer_id']}.json").read_text(encoding="utf-8"))
                    if pair.get("customer_id")
                    else None
                )
                out = bot.compose(cat, merch, trg, cust)
                self.assertTrue(out["body"])
                self.assertNotIn("http", out["body"].lower())
                expected_send_as = "merchant_on_behalf" if cust is not None else "vera"
                self.assertEqual(out["send_as"], expected_send_as)

            # Test §7.4 conversation_handlers.respond
            state = ConversationState(
                conversation_id="conv_handler_test",
                merchant=self.merchants["m_001_drmeera_dentist_delhi"],
                category=self.categories["dentists"],
                trigger=self.triggers["trg_001_research_digest_dentists"],
            )
            r = respond(state, "Btw can you also help me with my GST filing this month?")
            self.assertEqual(r["action"], "send")
            self.assertIn("outside", r["body"].lower())

    def test_phase3_appended_digest_visible_in_brief(self) -> None:
        cat_v2 = json.loads(json.dumps(self.categories["dentists"]))
        new_digest = {
            "id": "d_2026W18_new_sterilization",
            "kind": "compliance",
            "title": "IDA May 2026 sterilization checklist updated",
            "source": "IDA Circular May 2026",
            "summary": "Class-B autoclave spore test weekly log required.",
            "actionable": "Log weekly spore strip check in clinic register",
        }
        cat_v2["digest"].append(new_digest)
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        trg = {
            "id": "trg_new_sterilization",
            "scope": "merchant",
            "kind": "regulation_change",
            "source": "external",
            "merchant_id": meera["merchant_id"],
            "customer_id": None,
            "payload": {"category": "dentists", "top_item_id": new_digest["id"]},
            "urgency": 4,
            "suppression_key": "compliance:sterilization:2026",
            "expires_at": "2026-12-30T00:00:00Z",
        }
        brief = composer.build_grounded_brief(cat_v2, meera, trg)
        digest_ids = [d["id"] for d in brief["all_digest_items_summary"]]
        self.assertIn(new_digest["id"], digest_ids)
        self.assertEqual(brief["matched_digest_item"]["id"], new_digest["id"])

    def test_multi_model_fallback_on_503_service_unavailable(self) -> None:
        good_payload = json.dumps(
            {
                "body": "Dr. Meera, JIDA Oct 2026 (p.14) reported 38% lower caries recurrence with 3-mo recall across 2,100 patients. Want the 2-min abstract?",
                "cta": "binary_yes_no",
                "send_as": "vera",
                "template_name": "vera_research_digest_v1",
                "template_params": ["Dr. Meera", "JIDA Oct 2026", "38% lower caries"],
                "rationale": "Fallback Gemini model succeeded after 503 on primary.",
            }
        )

        async def _fake_create(**kwargs):
            if kwargs["model"] == composer.DEFAULT_MODEL:
                raise RuntimeError("Error code: 503 - service_unavailable high demand")
            return SimpleNamespace(output_text=good_payload)

        mock_client = MagicMock()
        mock_client.aio.interactions.create = AsyncMock(side_effect=_fake_create)

        self.client.post(
            "/v1/context",
            json={"scope": "category", "context_id": "dentists", "version": 1, "payload": self.categories["dentists"], "delivered_at": "2026-04-26T09:00:00Z"},
        )
        meera = self.merchants["m_001_drmeera_dentist_delhi"]
        self.client.post(
            "/v1/context",
            json={"scope": "merchant", "context_id": meera["merchant_id"], "version": 1, "payload": meera, "delivered_at": "2026-04-26T09:00:00Z"},
        )
        trg = self.triggers["trg_001_research_digest_dentists"]
        self.client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": trg["id"], "version": 1, "payload": trg, "delivered_at": "2026-04-26T09:00:00Z"},
        )

        with patch.object(composer, "get_genai_client", return_value=mock_client):
            res = self.client.post(
                "/v1/tick",
                json={"now": "2026-04-26T10:35:00Z", "available_triggers": [trg["id"]]},
            )
        self.assertEqual(res.status_code, 200)
        actions = res.json()["actions"]
        self.assertEqual(len(actions), 1)
        self.assertIn("2,100 patients", actions[0]["body"])
        diag = self.client.get("/v1/diagnostics").json()
        self.assertEqual(diag["last_outcome"], "ok")
        self.assertEqual(diag["last_model_used"], composer.MODEL_CHAIN[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
