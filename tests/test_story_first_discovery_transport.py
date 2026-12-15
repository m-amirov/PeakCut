import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import ai, ai_budget, cinematic, cinematic_ai, story_arc_integration, story_arc_intelligence, movie_story_graph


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

    def test_restart_replays_saved_story_first_contract_from_recovery_snapshot(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-snapshot-replay-") as directory:
            root = Path(directory)
            model = "google/gemini-3.1-flash-lite"
            response = {"links": []}
            prompt = story_arc_integration.dedicated_discovery_prompt(self.contract)
            provider_prompt = ai._json_object_prompt(prompt, self.contract["schema"])
            digest = ai_budget.response_hash(response)
            manifest = {
                "status": "SUCCESS", "purpose": "Cinematic Story First Discovery",
                "model": model, "paid_call_made": True, "source_sha256": SOURCE,
                "response": response, "response_hash": digest,
                "request_key": ai_budget.BudgetLedger.request_key(
                    provider_prompt, model, "Cinematic Story First Discovery", multimodal=False),
                "reservation_id": "settled-test-reservation",
                "payload": cinematic_ai.payload_manifest(provider_prompt, [], None),
                "generation_status": "COMPLETE",
            }
            (root / "ai-scene-selection.json").write_text(
                json.dumps({"status": "BLOCKED", "failure_kind": "STORY_FIRST_PRECONDITION_SPEECH_INDEX"}),
                encoding="utf-8")
            (root / "ai-request-discovery.json").write_text(json.dumps(manifest), encoding="utf-8")
            snapshot = root / "recovery-history" / "20261215-120000-test"
            snapshot.mkdir(parents=True)
            (snapshot / "snapshot.json").write_text(json.dumps({
                "job_id": "cin-snapshot-replay", "source_sha256": SOURCE,
            }), encoding="utf-8")
            (snapshot / "ai-scene-selection.json").write_text(json.dumps({
                "status": "BLOCKED", "story_first_contract": self.contract,
                "story_arc_graph": self.graph,
                "story_arc_provenance": {"source_sha256": SOURCE},
                "local_recovery": {"status": "RECOVERED_LOCAL_PLAN_READY"},
                "story_first_transport": {"status": "PASS"},
            }), encoding="utf-8")
            request, graph, gate = cinematic._saved_story_first_request(
                {"id": "cin-snapshot-replay", "dir": str(root), "source_sha256": SOURCE},
                {"discovery_model": model})
            self.assertEqual(gate["status"], "PASS")
            self.assertEqual(request["contract"]["graph_digest"], self.contract["graph_digest"])
            self.assertEqual(graph["graph"]["graph_digest"], self.graph["graph"]["graph_digest"])
            self.assertEqual(gate["response"], response)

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

    def test_validated_story_first_arc_uses_direct_local_route_without_director(self):
        with tempfile.TemporaryDirectory() as directory:
            unit_rows = []
            blocks = []
            events = []
            scenes = []
            selected = []
            intervals = []
            for index, start in enumerate((0.0, 100.0, 200.0)):
                event_id = f"event-{index + 1}"
                shot_id = f"shot-{index + 1}"
                unit = {"id": f"unit-{index + 1}", "start": start, "end": start + 10,
                        "text": f"Complete source line {index + 1}", "complete": True}
                block = {"id": f"block-{index + 1}", "source_event_id": event_id,
                         "source_event_ids": [event_id], "source_start": start,
                         "source_end": start + 10, "dialogue_units": [unit]}
                event = {"id": event_id, "start": start, "end": start + 10,
                         "duration": 10.0, "shot_ids": [shot_id],
                         "dialogue_units": [unit]}
                blocks.append(block)
                events.append(event)
                scenes.append({"id": shot_id, "start": start, "end": start + 10,
                               "duration": 10.0, "excluded": False,
                               "sharpness": 100, "motion_intensity": 0.2,
                               "visual_group_id": f"group-{index + 1}"})
                selected.append({**event, "_story_block_id": block["id"],
                                 "_story_unit_ids": [unit["id"]],
                                 "_story_units": [unit]})
                intervals.append({"id": f"moment-{index + 1}", "event_id": event_id,
                                  "start": start, "end": start + 10})
            report = {"status": "PASS", "story_first": True,
                      "natural_duration_seconds": 30.0,
                      "selected_source_intervals": intervals,
                      "event_ids": [row["id"] for row in selected],
                      "complete_unit_ids": [row["_story_units"][0]["id"] for row in selected]}
            story_result = {"status": "available", "model": "mock-discovery", "calls": 1,
                            "tokens": 0, "spent": 0, "answer": {"links": []},
                            "response": {"links": []}, "audit": {}, "provider_usage": {},
                            "story_arc": {"status": "PASS", "selected": [report]},
                            "story_first_transport": {}, "story_first_contract": {},
                            "budget_preflight": {}, "candidate_event_ids": [row["id"] for row in events]}
            request = {"status": "PASS", "contract": {}, "prompt": "mock",
                       "schema": {}, "images": [], "transport": {}}
            graph_payload = {"status": "PASS", "graph": {}}
            options = cinematic.normalize_options(cinematic.story_product_options({
                "story_arc_mode": "story_first", "story_arc_require_candidate": True,
                "director_budget_usd": 0.0, "director_budget_permission": False}))
            with patch.object(cinematic, "_story_arc_full_source_provenance",
                              return_value={"status": "PASS", "source_sha256": "source-sha",
                                            "source_duration_seconds": 240}), \
                 patch.object(cinematic.cinematic_stage6d, "build_semantic_blocks",
                              return_value=blocks), \
                 patch.object(cinematic.story_arc_integration, "build_production_graph",
                              return_value=graph_payload), \
                 patch.object(cinematic, "_story_first_discovery_payload",
                              return_value=request), \
                 patch.object(cinematic, "_story_first_discovery_request",
                              return_value=story_result), \
                 patch.object(cinematic, "_story_first_targeted_expansion",
                              return_value=(request, story_result)), \
                 patch.object(cinematic, "_build_compact_ai_payloads", return_value={
                     "candidates": events, "mode_context": {}, "discovery_rows": [],
                     "discovery_images": [], "discovery_prompt": "", "discovery_schema": {},
                     "director_prompt": "", "director_images": [], "director_rows": [],
                     "whole_stories": []}), \
                 patch.object(cinematic.story_arc_integration, "candidate_to_story_inputs",
                              return_value=(selected, report)), \
                 patch.object(cinematic, "_ask_ai_with_budget",
                              side_effect=AssertionError("Final Director must not be called")) as call:
                result = cinematic._ai_scene_notes(
                    {"dir": directory, "id": "direct-story-first"}, events, options,
                    {}, None, dialogue=[])
            call.assert_not_called()
            self.assertEqual(result["director_response_status"],
                             "DIRECTOR_SKIPPED_SOURCE_BOUND_STORY_ARC")
            self.assertEqual(result["plan_source"], "STORY_FIRST_LOCAL_PLAN")
            self.assertEqual(result["story_first_direct_validation"]["status"], "PASS")

    def test_dedicated_payload_has_exact_alias_scope_and_no_legacy_rows(self):
        payload = cinematic._story_first_discovery_payload(self.graph, {})
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["transport"]["response_format"], {"type": "json_object"})
        self.assertEqual(payload["images"], [])
        self.assertIn("complete canonical dialogue", payload["prompt"])
        self.assertEqual(payload["contract"]["graph_digest"], self.graph["graph"]["graph_digest"])
        self.assertTrue(payload["contract"]["alias_table_digest"])

    def test_dedicated_packets_never_expose_two_moments_from_one_source_event(self):
        for packet in self.contract["transport_packets"]:
            event_ids = [
                self.contract["alias_table"]["moments"][moment["id"]]["event_id"]
                for moment in packet["moments"]]
            self.assertEqual(len(event_ids), len(set(event_ids)))

    def test_safe_recovery_drops_only_independent_invalid_links(self):
        packet = next(row for row in self.contract["transport_packets"] if len(row["moments"]) >= 3)
        left, middle, right = packet["moments"][:3]
        answer = {"links": [
            {"a": left["id"], "b": middle["id"], "ea": left["evidence_ids"][0],
             "eb": middle["evidence_ids"][0], "r": "callback", "s": 90},
            {"a": "m999", "b": right["id"], "ea": "e999",
             "eb": right["evidence_ids"][0], "r": "callback", "s": 90},
        ]}
        result = story_arc_integration.recover_story_first_response(self.contract, answer)
        self.assertEqual(result["status"], "RECOVERED")
        self.assertEqual(len(result["excluded_links"]), 1)
        self.assertEqual(result["replay_validation"]["status"], "PASS")
        self.assertEqual(result["replay_validation"]["accepted_link_count"], 1)

    def test_safe_recovery_fails_closed_on_global_contract_binding(self):
        broken = {**self.contract, "alias_table_digest": "wrong"}
        result = story_arc_integration.recover_story_first_response(
            broken, {"links": []})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["reason"], "global_response_contract_failure")

    def test_safe_recovery_keeps_one_exact_duplicate(self):
        packet = next(row for row in self.contract["transport_packets"] if len(row["moments"]) >= 2)
        left, right = packet["moments"][:2]
        link = {"a": left["id"], "b": right["id"], "ea": left["evidence_ids"][0],
                "eb": right["evidence_ids"][0], "r": "callback", "s": 90}
        result = story_arc_integration.recover_story_first_response(
            self.contract, {"links": [link, link]})
        self.assertEqual(result["status"], "RECOVERED")
        self.assertEqual(result["answer"], {"links": [link]})

    def test_story_first_batch_checkpoint_is_reused_without_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "batch" / "ai-budget-ledger.json"
            job = {"dir": directory, "source_sha256": SOURCE}
            options0 = {"batch_total": 4, "batch_index": 0,
                        "batch_shared_ledger_path": str(ledger),
                        "discovery_model": "google/gemini-3.1-flash-lite"}
            request = {"status": "PASS", "contract": self.contract, "prompt": "p",
                       "schema": self.contract["schema"], "transport": {}}
            result = {"status": "available", "model": options0["discovery_model"],
                      "story_arc": {"status": "PASS", "selected": []},
                      "new_paid_ai_calls": 1, "new_paid_ai_calls_usd": 0.001}
            (Path(directory) / "ai-request-discovery.json").write_text(
                '{"paid_call_made":true,"model":"google/gemini-3.1-flash-lite",'
                '"response_hash":"saved","audit":{}}', encoding="utf-8")
            with patch.object(cinematic, "_json_read", wraps=cinematic._json_read):
                # The helper only needs the settled-manifest marker here; the
                # response itself is already captured in the immutable shared
                # checkpoint used by sibling workers.
                cinematic._write_batch_story_first_shared(
                    job, options0, {"status": "PASS"}, request, result)
            options1 = {**options0, "batch_index": 1}
            cached = cinematic._load_batch_story_first_shared(job, options1)
            self.assertIsNotNone(cached)
            self.assertEqual(cached["result"]["status"], "available")
            self.assertEqual(cached["result"]["new_paid_ai_calls"], 1)

    def test_batch_source_cache_rebinds_legacy_sibling_atomically(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
                cinematic, "_all_jobs") as all_jobs:
            root = Path(directory)
            source_root = root / "source"
            sibling_root = root / "sibling"
            frame = "frames/scene-v2-0001.jpg"
            (source_root / "frames").mkdir(parents=True)
            (sibling_root / "frames").mkdir(parents=True)
            (source_root / frame).write_bytes(b"canonical-frame")
            (sibling_root / frame).write_bytes(b"stale-frame")
            source_job = {
                "id": "cin-source", "user": "u", "dir": str(source_root),
                "source_sha256": SOURCE, "status": "error", "created": 1,
                "options": {"batch_id": "batch", "batch_index": 0},
            }
            sibling_job = {
                "id": "cin-sibling", "user": "u", "dir": str(sibling_root),
                "source_sha256": SOURCE, "status": "error", "created": 2,
                "options": {"batch_id": "batch", "batch_index": 1},
            }
            scene = {
                "version": cinematic.SCENE_ANALYSIS_VERSION,
                "source_sha256": SOURCE,
                "configuration_fingerprint": cinematic._scene_analysis_config_fingerprint(),
                "completed_stages": ["scene_features", "scene_boundaries",
                                     "scene_representatives", "visual_groups"],
                "scenes": [{"id": "scene-0001", "start": 0, "end": 30,
                            "representative_frame": frame}],
            }
            legacy_scene = {"version": "cinematic-scenes-6c",
                            "scenes": [{"id": "scene-0001",
                                        "representative_frame": frame}]}
            event = {"version": cinematic.SEMANTIC_VERSION,
                     "events": [{"id": "event-0001"}]}
            provenance = {"source_sha256": SOURCE}
            for root_dir, scene_payload in ((source_root, scene),
                                            (sibling_root, legacy_scene)):
                cinematic._json_write(root_dir / "scene-analysis.json", scene_payload)
                cinematic._json_write(root_dir / "event-analysis.json", event)
                cinematic._json_write(root_dir / "analysis-provenance.json", provenance)
            all_jobs.return_value = [source_job, sibling_job]
            canonical = cinematic._batch_source_analysis_cache_job(sibling_job)
            self.assertEqual(canonical["id"], "cin-source")
            result = cinematic._seed_batch_source_analysis_cache(sibling_job, canonical)
            self.assertEqual(result["id"], "cin-source")
            self.assertTrue(sibling_job["reuse_cached_scene_analysis"])
            self.assertEqual(cinematic._json_read(
                sibling_root / "scene-analysis.json", {}).get("version"),
                cinematic.SCENE_ANALYSIS_VERSION)
            self.assertEqual((sibling_root / frame).read_bytes(), b"canonical-frame")
            self.assertTrue(list((sibling_root / "recovery-history").glob("source-cache-*/scene-analysis.json")))
            self.assertEqual(sibling_job["source_cache"]["new_paid_ai_calls"], 0)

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


    def _exact_contract(self, graph, moments):
        schema = movie_story_graph._schema(24)
        payload = {"graph_digest": graph["graph_digest"], "moments": [
            {**row, **graph["evidence"][row["id"]]} for row in moments]}
        payload["request_id"] = "links-" + story_arc_intelligence._digest([payload, schema])[:24]
        packet = {"payload": payload, "schema": schema}
        base = {"packets": {"packets": [packet], "graph_digest": graph["graph_digest"]}}
        return story_arc_integration._encode_dedicated_contract(graph, base)

    def test_exact_vocabulary_and_invalid_relation_count(self):
        prompt = story_arc_integration.dedicated_discovery_prompt(self.contract)
        for relation in story_arc_intelligence.RELATIONS:
            self.assertIn(relation + ":", prompt)
        packet = next(row for row in self.contract["transport_packets"] if len(row["moments"]) >= 3)
        rows = packet["moments"][:3]
        links = [{"a": a["id"], "b": b["id"], "ea": a["evidence_ids"][0],
                  "eb": b["evidence_ids"][0], "r": "dialogue_continuation", "s": 90}
                 for a, b in zip(rows, rows[1:])]
        bad = story_arc_integration.validate_story_first_response(self.contract, {"links": links})
        self.assertEqual(bad["status"], "FAIL")
        self.assertEqual(bad["valid_link_count"], 0)
        self.assertEqual(bad["accepted_link_count"], 0)
        self.assertEqual(len(bad["retrieval_hypotheses"]), 2)
        self.assertEqual(bad["responses"], {})
        self.assertNotIn("score", bad["retrieval_hypotheses"][0])
        mixed = story_arc_integration.validate_story_first_response(
            self.contract, {"links": [{**links[0], "r": "callback"}, links[1]]})
        self.assertEqual(mixed["valid_link_count"], 1)
        self.assertEqual(mixed["accepted_link_count"], 0)
        self.assertEqual(mixed["responses"], {})

    def test_non_hashable_alias_and_duplicate_links_are_rejected(self):
        graph = self.graph["graph"]
        contract = self._exact_contract(graph, graph["catalog"]["moments"][:2])
        a, b = contract["transport_packets"][0]["moments"]
        link = {"a": a["id"], "b": b["id"], "ea": a["evidence_ids"][0],
                "eb": b["evidence_ids"][0], "r": "callback", "s": 90}
        for key in ("a", "b", "ea", "eb"):
            for bad in ([], {}, 123, None):
                result = story_arc_integration.validate_story_first_response(
                    contract, {"links": [{**link, key: bad}]})
                self.assertEqual(result["status"], "FAIL")
                self.assertEqual(result["valid_link_count"], 0)
        duplicate = story_arc_integration.validate_story_first_response(contract, {"links": [link, link]})
        self.assertEqual(duplicate["valid_link_count"], 0)
        self.assertEqual(duplicate["retrieval_hypotheses"], [])

    def test_shared_evidence_in_alternative_moments_has_distinct_aliases(self):
        blocks = _blocks(2)
        block = blocks[0]
        block["dialogue_units"] = [
            {"id": "u1", "start": 0., "end": 5., "text": "Первая реплика", "complete": True},
            {"id": "u1b", "start": 5., "end": 10., "text": "Вторая реплика", "complete": True}]
        graph = movie_story_graph.build_movie_graph(
            blocks, [unit for row in blocks for unit in row["dialogue_units"]],
            source_sha256=SOURCE, source_duration=500)
        alternatives = [row for row in graph["catalog"]["moments"] if "u1" in row["evidence_ids"]]
        self.assertEqual(len(alternatives), 2)
        other = next(row for row in graph["catalog"]["moments"] if row["event_id"] == "e2")
        contract = self._exact_contract(graph, alternatives + [other])
        a, b, c = contract["transport_packets"][0]["moments"]
        self.assertNotEqual(a["evidence_ids"][0], b["evidence_ids"][0])
        for moment in (a, b):
            answer = {"links": [{"a": moment["id"], "b": c["id"], "ea": moment["evidence_ids"][0],
                                 "eb": c["evidence_ids"][0], "r": "callback", "s": 90}]}
            self.assertEqual(story_arc_integration.validate_story_first_response(contract, answer)["status"], "PASS")
        wrong = {"links": [{"a": b["id"], "b": c["id"], "ea": a["evidence_ids"][0],
                            "eb": c["evidence_ids"][0], "r": "callback", "s": 90}]}
        self.assertEqual(story_arc_integration.validate_story_first_response(contract, wrong)["status"], "FAIL")

    def test_targeted_expansion_uses_new_scope_and_requires_fresh_links(self):
        graph = self.graph["graph"]
        initial = self._exact_contract(graph, graph["catalog"]["moments"][:2])
        a, b = initial["transport_packets"][0]["moments"]
        answer = {"links": [{"a": a["id"], "b": b["id"], "ea": a["evidence_ids"][0],
                             "eb": b["evidence_ids"][0], "r": "dialogue_continuation", "s": 90}]}
        validation = story_arc_integration.validate_story_first_response(initial, answer)
        expanded = story_arc_integration.targeted_expansion_contract(graph, initial, validation)
        self.assertIsNotNone(expanded)
        self.assertTrue(expanded["expansion"])
        self.assertNotEqual(expanded["packet_scope_digest"], initial["packet_scope_digest"])
        packet = expanded["transport_packets"][0]
        self.assertTrue(packet["new_aliases"])
        empty = story_arc_integration.validate_story_first_response(expanded, {"links": []})
        planned = story_arc_integration.plan_from_discovery(self.graph, expanded, empty["responses"])
        self.assertEqual(planned["selected"], [])
        fresh = {"links": [{"a": a["id"], "b": b["id"], "ea": a["evidence_ids"][0],
                            "eb": b["evidence_ids"][0], "r": "callback", "s": 90}
                           for a, b in zip(packet["moments"], packet["moments"][1:])]}
        reviewed = story_arc_integration.validate_story_first_response(expanded, fresh)
        self.assertEqual(reviewed["status"], "PASS")
        result = story_arc_integration.filter_targeted_expansion_candidates(expanded,
            story_arc_integration.plan_from_discovery(self.graph, expanded, reviewed["responses"]))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["selected"][0]["natural_duration_seconds"], 30)

    def test_targeted_expansion_requires_explicit_opt_in(self):
        graph = self.graph["graph"]
        initial = self._exact_contract(graph, graph["catalog"]["moments"][:2])
        a, b = initial["transport_packets"][0]["moments"]
        answer = {"links": [{"a": a["id"], "b": b["id"], "ea": a["evidence_ids"][0],
                             "eb": b["evidence_ids"][0], "r": "dialogue_continuation", "s": 90}]}
        validation = story_arc_integration.validate_story_first_response(initial, answer)
        request = {"status": "PASS", "contract": initial, "transport": {"status": "PASS"}}
        result = {"status": "BLOCKED", "failure_kind": "STORY_LINK_RESPONSE_VALIDATION",
                  "response_summary": validation, "calls": 1, "tokens": 100,
                  "new_paid_ai_calls": 1, "new_paid_ai_calls_usd": .001}
        with tempfile.TemporaryDirectory() as directory, patch.object(
                cinematic, "_story_first_discovery_request", side_effect=AssertionError("paid call")) as call:
            _, outcome = cinematic._story_first_targeted_expansion(
                {"dir": directory}, {}, self.graph, request, result)
            self.assertEqual(outcome["targeted_expansion_status"], "READY_NOT_AUTHORIZED")
            self.assertTrue((Path(directory) / "story-first-expansion-preview.json").is_file())
            call.assert_not_called()
        opts = cinematic.normalize_options(cinematic.story_product_options(
            {"story_arc_mode": "story_first", "story_arc_expansion_allowed": True}))
        self.assertIs(opts["story_arc_expansion_allowed"], True)

    def test_expansion_request_artifact_is_separate(self):
        from studio import cinematic_ai
        self.assertEqual(cinematic_ai._artifact_path({"dir": "."}, "Cinematic Story First Expansion").name,
                         "ai-request-story-expansion.json")


    def test_reported_v122_link_shape_without_evidence_is_rejected(self):
        raw = {"links": [{"a": "m001", "b": "m003", "r": "setup_payoff", "s": 85},
                         {"a": "m007", "b": "m010", "r": "character_development", "s": 75}]}
        result = story_arc_integration.validate_story_first_response(self.contract, raw)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["accepted_link_count"], 0)
        self.assertEqual(result["valid_link_count"], 0)

    def test_whole_arc_review_production_request_and_source_adapter(self):
        graph = self.graph["graph"]
        whole = story_arc_integration.story_arc_whole_selection
        mids = [row["id"] for row in graph["catalog"]["moments"][:3]]
        contract = whole.build_contract(graph, [{"moment_ids": mids}])
        request = {"status": "PASS", "contract": contract, "prompt": whole.prompt(contract),
                   "schema": contract["schema"], "transport": {"status": "PASS"}, "images": [],
                   "candidate_event_ids": contract["candidates"][0]["event_ids"]}
        options = {"story_arc_mode": "story_first", "story_arc_expansion_allowed": True,
                   "director_budget_permission": True, "ai_budget_usd": .08,
                   "discovery_model": "google/gemini-3.1-flash-lite"}
        views = contract["payload"]
        sequence = views["candidates"][0]["sequence"]
        review = {"id": "c01", "accepted": True, "score": 85, "reason": "Complete story",
                  "hook": views["moments"][sequence[0]]["dialogue"][0]["id"],
                  "payoff": views["moments"][sequence[-1]]["dialogue"][-1]["id"]}
        with tempfile.TemporaryDirectory() as directory, patch.object(
                cinematic, "_director_budget_plan",
                return_value={"status": "AVAILABLE", "max_expected_cost_usd": .001}), patch.object(
                cinematic, "_director_budget_preflight", return_value=(True, "", .05)), patch.object(
                cinematic, "_ask_ai_with_budget",
                return_value=({"reviews": [review]}, "mock-discovery", 100)) as call:
            result = cinematic._story_first_discovery_request(
                {"dir": directory}, options, self.graph, request)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(call.call_args.kwargs["purpose"], "Cinematic Story First Whole Arc Review")
            self.assertEqual(call.call_args.kwargs["structured_mode"], "json_object")
        self.assertEqual(result["status"], "available")
        row = result["story_arc"]["selected"][0]
        self.assertEqual(row["semantic_provenance"], "WHOLE_ARC_AI_REVIEW_ACCEPTED")
        self.assertEqual(row["link_evidence"], [])
        blocks = _blocks()
        events = [{"id": b["source_event_id"], "start": b["dialogue_units"][0]["start"],
                   "end": b["dialogue_units"][0]["end"]} for b in blocks]
        converted = story_arc_integration.candidate_to_story_inputs(graph, row, events, blocks)
        self.assertIsNotNone(converted)
        self.assertEqual(converted[1]["semantic_provenance"], "WHOLE_ARC_AI_REVIEW_ACCEPTED")
        self.assertEqual(cinematic._story_first_direct_arc_validation(*converted)["status"], "PASS")
        with patch.object(cinematic, "_ask_ai_with_budget",
                          side_effect=AssertionError("paid request")) as call:
            denied = cinematic._story_first_discovery_request(
                {"dir": tempfile.gettempdir()}, {**options, "story_arc_expansion_allowed": False},
                self.graph, request)
            self.assertEqual(denied["failure_kind"], "EXPANSION_NOT_AUTHORIZED")
            invalid = cinematic._story_first_discovery_request(
                {"dir": tempfile.gettempdir()}, options, self.graph,
                {**request, "prompt": request["prompt"] + " changed"})
            self.assertEqual(invalid["failure_kind"], "WHOLE_ARC_CONTRACT_INVALID")
            call.assert_not_called()

    def test_prepare_whole_review_from_saved_expansion_without_provider(self):
        graph = self.graph["graph"]
        initial = self._exact_contract(graph, graph["catalog"]["moments"][:2])
        a, b = initial["transport_packets"][0]["moments"]
        answer = {"links": [{"a": a["id"], "b": b["id"], "ea": a["evidence_ids"][0],
                             "eb": b["evidence_ids"][0], "r": "callback", "s": 90}]}
        validation = story_arc_integration.validate_story_first_response(initial, answer)
        expansion = story_arc_integration.targeted_expansion_contract(graph, initial, validation)
        self.assertIsNotNone(expansion)
        blocks = _blocks()
        events = [{"id": b["source_event_id"], "start": b["dialogue_units"][0]["start"],
                   "end": b["dialogue_units"][0]["end"]} for b in blocks]
        with patch.object(cinematic, "_ask_ai_with_budget",
                          side_effect=AssertionError("paid request")) as call:
            prepared = cinematic._prepare_story_first_whole_arc_request(
                self.graph, expansion, {}, events=events, semantic_blocks=blocks,
                transport={"status": "PASS"})
            self.assertEqual(prepared["status"], "PASS")
            self.assertEqual(prepared["contract"]["response_key"], "reviews")
            self.assertEqual(prepared["contract"]["technical_admission"], "CALLER_CHECKED")
            call.assert_not_called()
        from studio import cinematic_ai
        self.assertEqual(cinematic_ai._artifact_path({"dir": "."}, "Cinematic Story First Whole Arc Review").name,
                         "ai-request-story-expansion.json")


if __name__ == "__main__":
    unittest.main()
