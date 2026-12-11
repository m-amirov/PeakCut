import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import ai, ai_budget, cinematic, story_arc_integration


SOURCE = "d" * 64


def _blocks(count=4):
    rows = []
    for index in range(count):
        start = float(index * 100)
        unit = {"id": f"u{index + 1}", "start": start, "end": start + 10,
                "text": f"Каноническая реплика {index + 1}", "complete": True}
        rows.append({"id": f"e{index + 1}", "source_event_id": f"e{index + 1}",
                     "source_connected": True,
                     "source_intervals": [{"source_id": f"s{index + 1}",
                                           "start": start, "end": start + 10}],
                     "dialogue_units": [unit]})
    return rows


def _proof():
    return {"status": "PASS", "source_sha256": SOURCE,
            "provenance_origin": "test_full_source_index_proof"}


class StoryFirstDiscoveryTransportTests(unittest.TestCase):
    def setUp(self):
        rows = _blocks()
        self.graph = story_arc_integration.build_production_graph(
            blocks=rows, canonical_units=[row["dialogue_units"][0] for row in rows],
            source_sha256=SOURCE, source_duration=500, full_source_provenance=_proof())
        self.assertEqual(self.graph["status"], "PASS")
        self.contract = story_arc_integration.dedicated_discovery_contract(
            self.graph["graph"], max_packets=6, max_moments=5,
            max_bytes=5500, max_total_bytes=30000)

    def test_missing_speech_index_is_zero_call_strict_blocker(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
                cinematic, "_ask_ai_with_budget", side_effect=AssertionError("provider call")):
            result = cinematic._ai_scene_notes(
                {"dir": directory, "source_sha256": SOURCE, "source": {"duration": 500}},
                [], {"story_arc_mode": "story_first", "ai_scene_selector": True})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["calls"], 0)
        self.assertEqual(result["failure_kind"], "STORY_FIRST_PRECONDITION_SPEECH_INDEX")

    def test_story_first_preview_is_strict_and_dedicated(self):
        with tempfile.TemporaryDirectory() as directory:
            preview = cinematic.build_cinematic_ai_previews(
                {"dir": directory, "source_sha256": SOURCE}, [],
                {"story_arc_mode": "story_first"}, {}, None, [])
        self.assertEqual(preview["status"], "BLOCKED")
        self.assertEqual(preview["failure_kind"], "STORY_FIRST_PRECONDITION_SPEECH_INDEX")
        self.assertEqual(preview["discovery"]["transport_mode"], "json_object")

    def test_missing_story_link_contract_is_zero_call_blocker(self):
        request = {"status": "BLOCKED", "reason": "story_link_contract_unavailable"}
        with patch.object(cinematic, "_ask_ai_with_budget",
                          side_effect=AssertionError("provider call")) as call:
            result = cinematic._story_first_discovery_request(
                {"dir": tempfile.gettempdir()}, {}, self.graph, request)
        self.assertEqual(result["calls"], 0)
        self.assertEqual(result["failure_kind"], "story_link_contract_unavailable")
        call.assert_not_called()

    def test_empty_links_is_valid_but_missing_links_is_not(self):
        missing = story_arc_integration.validate_story_first_response(self.contract, {})
        empty = story_arc_integration.validate_story_first_response(self.contract, {"links": []})
        self.assertEqual(missing["status"], "FAIL")
        self.assertFalse(missing["response_present"])
        self.assertEqual(empty["status"], "PASS")
        self.assertTrue(empty["empty_links"])

    def test_unknown_and_malformed_aliases_fail_closed(self):
        unknown = story_arc_integration.validate_story_first_response(
            self.contract, {"links": [{"a": "m999", "b": "m998", "ea": "e999",
                                        "eb": "e998", "r": "callback", "s": 90}]})
        self.assertEqual(unknown["status"], "FAIL")
        packet = next(row for row in self.contract["transport_packets"] if len(row["moments"]) >= 2)
        left, right = packet["moments"][:2]
        malformed = story_arc_integration.validate_story_first_response(
            self.contract, {"links": [{"a": left["id"], "b": right["id"],
                                        "ea": left["evidence_ids"][0], "eb": right["evidence_ids"][0],
                                        "r": "not-a-relation", "s": 90}]})
        self.assertEqual(malformed["status"], "FAIL")
        self.assertIn("relation_invalid", " ".join(malformed["errors"]))

    def test_valid_multi_moment_response_reaches_existing_story_adapter(self):
        packet = next(row for row in self.contract["transport_packets"] if len(row["moments"]) >= 3)
        moments = packet["moments"][:3]
        answer = {"links": [{"a": left["id"], "b": right["id"],
                             "ea": left["evidence_ids"][0], "eb": right["evidence_ids"][0],
                             "r": "callback", "s": 91}
                            for left, right in zip(moments, moments[1:])]}
        validation = story_arc_integration.validate_story_first_response(self.contract, answer)
        self.assertEqual(validation["status"], "PASS")
        planned = story_arc_integration.plan_from_discovery(
            self.graph, self.contract, validation["responses"])
        self.assertEqual(planned["status"], "PASS")
        self.assertTrue(planned["selected"])

    def test_no_candidate_stops_after_discovery_without_director(self):
        request = cinematic._story_first_discovery_payload(self.graph, {})
        with patch.object(cinematic, "_ask_ai_with_budget",
                          return_value=({"links": []}, "offline-model", 0)) as call:
            result = cinematic._story_first_discovery_request(
                {"dir": tempfile.gettempdir()},
                {"discovery_model": "google/gemini-3.1-flash-lite",
                 "ai_discovery_output_token_limit": 1024},
                self.graph, request)
        self.assertEqual(result["failure_kind"], "STORY_ARC_CANDIDATE_UNAVAILABLE")
        self.assertEqual(result["director_response_status"], "STORY_ARC_CANDIDATE_UNAVAILABLE")
        self.assertEqual(call.call_count, 1)

    def test_dedicated_payload_has_exact_alias_scope_and_no_legacy_rows(self):
        payload = cinematic._story_first_discovery_payload(self.graph, {})
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["transport"]["response_format"], {"type": "json_object"})
        self.assertEqual(payload["images"], [])
        self.assertIn("complete canonical dialogue", payload["prompt"])
        self.assertEqual(payload["contract"]["graph_digest"], self.graph["graph"]["graph_digest"])
        self.assertTrue(payload["contract"]["alias_table_digest"])

    def test_json_object_estimator_and_transport_identity_match(self):
        schema = self.contract["schema"]
        prompt = story_arc_integration.dedicated_discovery_prompt(self.contract)
        measured = ai_budget.measure_transport_request(
            prompt, schema, structured_mode="json_object", provider="openrouter",
            model="google/gemini-3.1-flash-lite", output_tokens=1024)
        estimate = ai_budget.estimate_request(
            "google/gemini-3.1-flash-lite", prompt, 1024, max_input_tokens=12000,
            schema=schema, structured_mode="json_object", provider="openrouter")
        self.assertEqual(measured["response_format"], {"type": "json_object"})
        self.assertEqual(estimate["transport_text_bytes"], measured["transport_text_bytes"])
        self.assertEqual(estimate["schema_bytes"], measured["schema_bytes"])
        self.assertEqual(estimate["serialized_request_sha256"], measured["serialized_request_sha256"])

    def test_provider_schema_complexity_is_diagnosed(self):
        self.assertEqual(
            ai._provider_http_failure_kind(400, "too many states for serving"),
            "PROVIDER_STRUCTURED_OUTPUT_INCOMPATIBILITY")
        self.assertEqual(ai._provider_http_failure_kind(400, "invalid request"), "http_error")

    def test_budget_plan_preserves_scene_first_and_supports_dedicated_stage(self):
        options = {"discovery_model": "google/gemini-3.1-flash-lite",
                   "director_model": "google/gemini-3.1-pro-preview",
                   "ai_discovery_output_token_limit": 1024,
                   "ai_director_output_token_limit": 1024}
        discovery = {"model": options["discovery_model"], "prompt": "discovery",
                     "images": [], "output_token_limit": 1024,
                     "max_input_tokens": 12000, "structured_mode": "json_object",
                     "schema": self.contract["schema"]}
        director = {"model": options["director_model"], "prompt": "director",
                    "images": [], "output_token_limit": 1024,
                    "max_input_tokens": 20000, "structured_mode": "json_schema",
                    "schema": {}}
        legacy = cinematic._director_budget_plan(
            {"dir": tempfile.gettempdir()}, options,
            request_previews={"discovery": discovery, "director": director})
        dedicated = cinematic._director_budget_plan(
            {"dir": tempfile.gettempdir()}, options, stages=("discovery",),
            request_previews={"discovery": discovery})
        self.assertEqual(legacy["planned_stages"], ["discovery", "director"])
        self.assertEqual(dedicated["planned_stages"], ["discovery"])
        self.assertNotIn("director", dedicated["requests"])
        self.assertEqual(dedicated["requests"]["discovery"]["transport_mode"], "json_object")


if __name__ == "__main__":
    unittest.main()
