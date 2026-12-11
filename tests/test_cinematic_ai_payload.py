"""No-call compact cinematic AI payload and structured-response regressions."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from studio import ai, ai_budget, brain, cinematic, cinematic_stage6d


def event(event_id="event-1", shot_id="scene-1", frame="frames/frame.jpg", start=1.0):
    return {
        "id": event_id, "start": start, "end": start + 5.0, "duration": 5.0,
        "shot_ids": [shot_id], "representative_frames": [frame],
        "dialogue": "A complete source-backed line.", "focus_mode": "face",
        "dominant_visual_group": "group-1", "local_discovery_score": 0.75,
        "face_shot_count": 1, "shot_count": 1, "subject_tracks": [{"internal": "must stay local"}],
    }


def scene(scene_id="scene-1"):
    return {"id": scene_id, "start": 1.0, "end": 6.0, "duration": 5.0,
            "motion_intensity": 0.4, "sharpness": 12.0, "brightness": 0.5,
            "face_detected": True, "subject_detections": [{"embedding": [1, 2]}],
            "subject_track_ids": ["track-1"]}


class CinematicAIPayloadTests(unittest.TestCase):
    def test_production_sized_utf8_payload_is_measured_as_real_transport(self):
        raw_prompt = "я" * (36511 // 2) + "x" * (36511 % 2)
        estimate = ai_budget.estimate_request(
            "google/gemini-3.1-flash-lite", raw_prompt, 1024,
            image_count=12, images=[(b"frame", "image/jpeg")] * 12,
            image_tokens_per_image=ai_budget.IMAGE_TOKENS_PER_IMAGE,
            max_input_tokens=12000, schema=brain.CINEMATIC_DISCOVERY_SCHEMA,
            structured_mode="auto", provider="openrouter")
        self.assertEqual(len(raw_prompt.encode("utf-8")), 36511)
        self.assertEqual(estimate["status"], "NOT_AVAILABLE")
        self.assertEqual(estimate["reason"], "text_input_limit_exceeded")
        self.assertGreater(estimate["transport_text_bytes"], estimate["input_bytes"])
        self.assertGreater(estimate["serialized_request_bytes"], estimate["transport_text_bytes"])
        self.assertEqual(estimate["image_count"], 12)

    def test_long_russian_dialogue_is_not_presented_as_a_partial_utterance(self):
        line = "Это длинная русская реплика, которую нельзя обрезать посередине мысли"
        self.assertEqual(cinematic._ai_complete_source_text(line + ".", 200), line + ".")
        self.assertEqual(cinematic._ai_complete_source_text(line, 20), "")

    def test_audience_shortlist_preserves_coverage_and_visual_reserve(self):
        events = [event(f"event-{i}", start=float(i * 5)) for i in range(40)]
        for row in events:
            row["dialogue"] = ""
            row["local_discovery_score"] = 0.1
        events[17]["dialogue"] = "Почему? Вот почему. Не может быть!"
        events[31]["local_discovery_score"] = 0.99
        shortlist = cinematic._event_candidates(events, 8)
        ids = [row["id"] for row in shortlist]
        self.assertEqual(len(ids), 8)
        self.assertEqual(len(set(ids)), 8)
        for i in (0, 17, 31, 39):
            self.assertIn(f"event-{i}", ids)
        self.assertEqual(shortlist, sorted(shortlist, key=lambda row: row["start"]))

    def test_adaptive_ai_context_has_range_and_no_hidden_midpoint(self):
        options = cinematic.normalize_options(cinematic.story_product_options({"duration": 45}))
        blocks = [{"id": "block-1", "dialogue_units": [{"id": "unit-1", "start": 0.0,
                                                            "end": 8.0, "complete": True}]}]
        context = cinematic._ai_mode_context(options, {}, {}, semantic_blocks=blocks)
        self.assertIsNone(context["target_duration_seconds"])
        self.assertEqual(context["duration_range_seconds"], {"min": 30.0, "max": 60.0})
        self.assertEqual(context["light_uniquization_speed"], 1.1)
        self.assertEqual(context["source_candidate_duration_range_seconds"], {"min": 33.0, "max": 66.0})
        self.assertEqual(context["candidate_scope"],
                         "complete_source_bound_conversation_windows_with_natural_30_60_second_bounds")

    def test_story_discovery_searches_full_arc_pool_before_diversity_selection(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-discovery-scope-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"bounded-preview")
            events = [event(f"event-{index}", f"scene-{index}", "frames/frame.jpg", float(index * 5 + 1))
                      for index in range(1, 5)]
            scenes = [scene(f"scene-{index}") for index in range(1, 5)]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            options = cinematic.normalize_options(cinematic.story_product_options({"duration": 45}))
            with patch("studio.cinematic._story_conversation_arc_candidates", return_value=[]) as search:
                cinematic._build_compact_ai_payloads(
                    {"dir": str(root)}, events, options, {}, {"title": "Test music"},
                    semantic_blocks=[], candidate_limit=4)
            self.assertIsNone(search.call_args.kwargs["limit"])

    def test_active_speaker_shortlist_keeps_timeline_coverage(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-active-scope-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"bounded-preview")
            events = [event(f"event-{index}", f"scene-{index}", "frames/frame.jpg", float(index * 5 + 1))
                      for index in range(10)]
            for index, row in enumerate(events):
                row["local_discovery_score"] = 1.0 - index / 10
            scenes = [scene(f"scene-{index}") for index in range(10)]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            blocks = []
            intervals = []
            for index, row in enumerate(events):
                start = float(row["start"])
                unit = {"id": f"unit-{index}", "start": start, "end": start + 2.0,
                        "source_interval": {"start": start, "end": start + 2.0},
                        "complete": True, "text": "A complete source-backed line."}
                blocks.append({"id": f"block-{index}", "source_event_id": row["id"],
                               "source_event_ids": [row["id"]], "dialogue_units": [unit]})
                intervals.append({"event_id": row["id"], "source_start": start, "source_end": start + 5.0,
                                  "status": "ELIGIBLE", "face_track_id": f"face-{index}"})
            options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2})
            options["_active_speaker_vertical_enforced"] = True
            options["_active_speaker_index"] = {"version": "test", "eligible_intervals": intervals}
            payload = cinematic._build_compact_ai_payloads(
                {"dir": str(root)}, events, options, {}, {"title": "Test music"},
                semantic_blocks=blocks, candidate_limit=4)
            ids = [row["id"] for row in payload["candidates"]]
            self.assertIn("event-0", ids)
            self.assertIn("event-9", ids)
            self.assertNotEqual(ids, ["event-9", "event-8", "event-7", "event-6"])

    def test_batch_discovery_checkpoint_is_source_bound_and_reusable(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-batch-discovery-") as tmp:
            root = Path(tmp)
            ledger = root / "batch" / "ai-budget-ledger.json"
            job = {"dir": str(root / "child-0"), "source_sha256": "source-sha"}
            Path(job["dir"]).mkdir()
            payload = {"discovery_prompt": "same source-wide request", "discovery_images": [(b"frame", "image/jpeg")],
                       "discovery_rows": [{"event_id": "event-1"}]}
            response = {"recommendations": [{"event_id": "event-1", "score": 90}]}
            (Path(job["dir"]) / "ai-request-discovery.json").write_text(
                json.dumps({"paid_call_made": True}), encoding="utf-8")
            options = cinematic.normalize_options({"batch_total": 3, "batch_index": 0,
                                                    "batch_shared_ledger_path": str(ledger),
                                                    "discovery_model": "google/gemini-3.1-flash-lite"})
            cinematic._write_batch_discovery_shared(
                job, options, payload, response, options["discovery_model"], {}, "COMPLETE")
            child_options = dict(options, batch_index=1)
            reused = cinematic._load_batch_discovery_shared(
                {"dir": str(root / "child-1"), "source_sha256": "source-sha"},
                child_options, payload, [{"id": "event-1"}])
            self.assertEqual(reused["response"], response)
            score_only = cinematic._event_recommendation_validation(
                {"status": "available", "recommendations": response["recommendations"]},
                [{"id": "event-1"}], allowed_event_ids=["event-1"], require_reason=False)
            self.assertEqual(score_only["status"], "PASS")
            director_strict = cinematic._event_recommendation_validation(
                {"status": "available", "recommendations": response["recommendations"]},
                [{"id": "event-1"}], allowed_event_ids=["event-1"], require_reason=True)
            self.assertEqual(director_strict["status"], "FAIL")
            self.assertIn("reason_required", director_strict["errors"][0])

    def test_batch_preflight_is_shared_without_becoming_a_fake_discovery_answer(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-batch-preflight-") as tmp:
            root = Path(tmp)
            ledger = root / "batch" / "ai-budget-ledger.json"
            child = root / "child-0"
            child.mkdir()
            job = {"dir": str(child), "source_sha256": "source-sha"}
            payload = {"discovery_prompt": "same source-wide request", "discovery_images": [(b"frame", "image/jpeg")],
                       "discovery_rows": [{"event_id": "event-1"}]}
            options = cinematic.normalize_options({"batch_total": 3, "batch_index": 0,
                                                    "batch_shared_ledger_path": str(ledger),
                                                    "discovery_model": "google/gemini-3.1-flash-lite"})
            plan = {"status": "AVAILABLE", "requests": {"discovery": {"status": "AVAILABLE"}}}
            cinematic._write_batch_discovery_preflight(job, options, payload, plan)
            child_options = dict(options, batch_index=1)
            loaded = cinematic._load_batch_discovery_preflight(
                {"dir": str(root / "child-1"), "source_sha256": "source-sha"}, child_options, payload)
            self.assertEqual(loaded, plan)
            self.assertIsNone(cinematic._load_batch_discovery_shared(
                {"dir": str(root / "child-1"), "source_sha256": "source-sha"},
                child_options, payload, [{"id": "event-1"}]))

    def test_director_payload_keeps_the_complete_local_story_candidate(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-payload-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"bounded-preview")
            events = [event(f"event-{index}", f"scene-{index}", "frames/frame.jpg", float(index * 5 + 1))
                      for index in range(1, 11)]
            scenes = [scene(f"scene-{index}") for index in range(1, 11)]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            options = cinematic.normalize_options({"ai_mode": "enabled"})
            selected = [row["id"] for row in events]
            payload = cinematic._build_compact_ai_payloads(
                {"dir": str(root)}, events, options, {}, {"title": "Test music"},
                semantic_blocks=[], selected_event_ids=selected)
            self.assertEqual(payload["director_event_ids"], selected)
            self.assertEqual([row["event_id"] for row in payload["director_rows"]], selected)

    def test_active_story_payload_is_vertical_semantic_and_source_bound(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-active-ai-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"not decoded; preview only")
            events = [event(), event("event-2", "scene-2", "frames/frame.jpg", 20.0)]
            scenes = [scene(), scene("scene-2")]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            blocks = [
                {"id": "block-1", "source_event_id": "event-1", "source_event_ids": ["event-1"],
                 "dialogue_units": [{"id": "unit-1", "start": 1.0, "end": 2.0,
                                     "complete": True, "text": "A complete source-backed line.",
                                     "context_before": "Question", "context_after": "Answer"}],
                 "dialogue_unit_ids": ["unit-1"]},
                {"id": "block-2", "source_event_id": "event-2", "source_event_ids": ["event-2"],
                 "dialogue_units": [], "dialogue_unit_ids": []},
            ]
            options = cinematic.normalize_options({
                "ai_mode": "enabled", "ai_scene_selector": True,
                "director_budget_usd": 0.2, "director_budget_permission": True,
            })
            options["_active_speaker_vertical_enforced"] = True
            options["_active_speaker_index"] = {
                "version": "cinematic-active-speaker-lightasd-test", "status": "PASS",
                "analysis_scope": "full_source_canonical_speech_index",
                "speech_index_fingerprint": "speech-fingerprint",
                "eligible_intervals": [{
                    "event_id": "event-1", "source_start": 1.0, "source_end": 2.0,
                    "available_duration": 1.0, "status": "ELIGIBLE",
                    "speaker_id": "speaker-1", "face_track_id": "face-1",
                    "active_speaker_evidence": {"status": "CONFIRMED"},
                }],
            }
            preview = cinematic.build_cinematic_ai_previews(
                {"dir": str(root)}, events, options, {}, {"title": "Test music"}, blocks)
            payload = preview["active_speaker_payload"]
            self.assertTrue(preview["active_speaker_payload_fingerprint"])
            self.assertEqual(payload["candidate_event_ids"], ["event-1"])
            self.assertIn("Create a coherent standalone story", preview["director"]["prompt"])
            self.assertIn("active_speaker_intervals", preview["director"]["prompt"])
            self.assertIn("available_vertical_seconds", preview["director"]["prompt"])
            self.assertEqual(payload["candidates"][0]["dialogue_units"][0]["complete"], True)

    def test_compact_preview_keeps_source_anchors_without_technical_arrays(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-compact-ai-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"not decoded; preview only")
            events = [event(), event("event-2", "scene-2", "frames/frame.jpg", 10.0)]
            scenes = [scene(), scene("scene-2")]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            blocks = [{"id": "block-1", "source_event_id": "event-1", "content": "A visual beat",
                       "dialogue_context": "The line is the setup", "action_or_emotion": "tension",
                       "theme_tags": ["story"], "dialogue_unit_ids": ["unit-1"]}]
            options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2})
            preview = cinematic.build_cinematic_ai_previews(
                {"dir": str(root)}, events, options, {}, {"title": "Test music"}, blocks)
            discovery = preview["discovery"]
            director = preview["director"]
            self.assertLessEqual(len(discovery["prompt"].encode("utf-8")), 12_000 * 3)
            self.assertLessEqual(len(director["prompt"].encode("utf-8")), 20_000 * 3)
            self.assertIn('"event_id"', discovery["prompt"])
            self.assertIn("Meme & Comedy", discovery["prompt"])
            self.assertIn("duration_range_seconds", discovery["prompt"])
            self.assertIn('"source_timestamps"', discovery["prompt"])
            self.assertIn('"source_shot_ids"', director["prompt"])
            self.assertIn('"semantic_anchor"', director["prompt"])
            self.assertNotIn('"subject_tracks"', discovery["prompt"])
            self.assertNotIn('"subject_detections"', discovery["prompt"])
            self.assertNotIn('"embedding"', director["prompt"])
            self.assertEqual(discovery["candidate_event_ids"], ["event-1", "event-2"])
            self.assertEqual(len(discovery["images"]), 2)
            self.assertEqual(len(director["images"]), 2)

    def test_recommendations_fail_closed_for_all_invalid_shapes(self):
        events = [{"id": "event-1"}, {"id": "event-2"}]
        base = {"status": "available"}
        cases = [
            ({}, "recommendations_missing_or_not_array"),
            ({"recommendations": []}, "recommendations_empty"),
            ({"recommendations": [{"event_id": "event-3", "score": 50, "reason": "x"}]}, "unknown_event_id"),
            ({"recommendations": [{"event_id": "event-1", "score": 101, "reason": "x"}]}, "score_out_of_range"),
            ({"recommendations": [{"event_id": "event-1", "score": 50, "reason": "x"},
                                  {"event_id": "event-1", "score": 40, "reason": "y"}]}, "duplicate_event_id"),
            ({"recommendations": [{"event_id": "event-2", "score": 50, "reason": "x"}]}, "event_id_not_in_request"),
        ]
        for recommendations, error in cases:
            with self.subTest(error=error):
                value = dict(base)
                value.update(recommendations)
                result = cinematic._event_recommendation_validation(
                    value, events, allowed_event_ids=["event-1"])
                self.assertEqual(result["status"], "FAIL")
                self.assertTrue(any(error in item for item in result["errors"]))

    def test_valid_response_requires_exact_sent_ids_and_passes_downstream(self):
        result = cinematic._event_recommendation_validation(
            {"status": "available", "recommendations": [
                {"event_id": "event-1", "score": 90, "story_score": 88,
                 "visual_score": 92, "reason": "source-backed"}]},
            [{"id": "event-1"}, {"id": "event-2"}], allowed_event_ids=["event-1"])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(list(result["recommendations"]), ["event-1"])
        with self.assertRaises(ai.AIError):
            ai._parse('{"recommendations": [')

    def test_cinematic_schemas_are_closed_and_required(self):
        self.assertEqual(ai._schema_errors(brain.CINEMATIC_DISCOVERY_SCHEMA, require_closed_objects=True), [])
        self.assertEqual(ai._schema_errors(brain.CINEMATIC_DIRECTOR_SCHEMA, require_closed_objects=True), [])
        self.assertEqual(ai._schema_errors(brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA, require_closed_objects=True), [])
        self.assertIn("recommendations", brain.CINEMATIC_DISCOVERY_SCHEMA["required"])
        self.assertIn("event_id", brain.CINEMATIC_DISCOVERY_SCHEMA["properties"]["recommendations"]["items"]["required"])
        self.assertIn("score", brain.CINEMATIC_DIRECTOR_SCHEMA["properties"]["recommendations"]["items"]["required"])
        discovery_items = brain.CINEMATIC_DISCOVERY_SCHEMA["properties"]["recommendations"]
        self.assertEqual(discovery_items["maxItems"], 14)
        self.assertEqual(discovery_items["items"]["required"], ["event_id", "score"])

    def test_director_transport_schema_is_smaller_and_does_not_duplicate_local_indexes(self):
        transport = brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA
        self.assertIsNot(transport, brain.CINEMATIC_DIRECTOR_SCHEMA)
        self.assertLess(
            len(json.dumps(transport, sort_keys=True).encode("utf-8")),
            len(json.dumps(brain.CINEMATIC_DIRECTOR_SCHEMA, sort_keys=True).encode("utf-8")),
        )
        self.assertNotIn("recommendations", transport["properties"])
        self.assertNotIn("scene_order", transport["properties"])
        self.assertNotIn("approved_shot_ids", transport["properties"])
        self.assertNotIn("dialogue_text", transport["properties"]["sequence"]["items"]["properties"])
        self.assertNotIn("enum", transport["properties"]["sequence"]["items"]["properties"]["phase"])
        self.assertNotIn("maxItems", transport["properties"]["sequence"])

    def test_transport_response_rebinds_indexes_and_rejects_bad_source_references(self):
        rows = [{"event_id": "event-1", "source_shot_ids": ["scene-1"],
                 "semantic_anchor": {"block_id": "block-1", "dialogue_unit_ids": ["unit-1"]}}]
        blocks = [{"id": "block-1", "source_event_id": "event-1"}]
        discovery = {"event-1": {"event_id": "event-1", "score": 90,
                                  "story_score": 88, "visual_score": 92, "reason": "source-backed"}}
        base = {"theme": "Theme", "concept": "Concept", "emotional_direction": "Tension",
                "opening_hook": "Hook", "build_up": "Build", "climax": "Climax",
                "resolution": "Resolution", "caption_intent": "Caption",
                "sequence": [{"block_id": "block-1", "phase": "climax", "reason": "Payoff",
                               "transition_reason": "First block", "required_dialogue_unit_ids": ["unit-1"]}]}
        normalized, validation = cinematic._normalize_director_transport_response(
            base, rows, blocks, discovery, cinematic.normalize_options({"edit_mode": "cinematic_story"}))
        self.assertEqual(validation["status"], "PASS")
        self.assertEqual(normalized["scene_order"], ["event-1"])
        self.assertEqual(normalized["approved_shot_ids"], ["scene-1"])
        self.assertEqual(normalized["recommendations"][0]["event_id"], "event-1")
        for bad, marker in (
            ({**base, "sequence": [{**base["sequence"][0], "block_id": "block-unknown"}]}, "unknown_sequence_block_id"),
            ({**base, "sequence": [base["sequence"][0], dict(base["sequence"][0])]}, "duplicate_sequence_block_id"),
            ({**base, "sequence": [{**base["sequence"][0], "required_dialogue_unit_ids": ["unit-unknown"]}]}, "unknown_sequence_dialogue_unit_id"),
            ({**base, "concept": ""}, "concept_missing"),
        ):
            with self.subTest(marker=marker):
                _normalized, failed = cinematic._normalize_director_transport_response(
                    bad, rows, blocks, discovery, cinematic.normalize_options({"edit_mode": "cinematic_story"}))
                self.assertEqual(failed["status"], "FAIL")
                self.assertTrue(any(marker in error for error in failed["errors"]))

    def test_openrouter_json_object_mode_is_explicit_and_has_no_schema_retry(self):
        response = {"theme": "Theme", "concept": "Concept", "sequence": []}

        class Reply:
            status_code = 200
            text = ""

            def json(self):
                return {"id": "req-json-object", "choices": [{"message": {"content": json.dumps(response)},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        seen = []
        with patch("studio.ai.provider", return_value="openrouter"), \
             patch("studio.ai.base_url", return_value="https://openrouter.ai/api/v1"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", side_effect=lambda url, **kwargs: (seen.append(kwargs["json"]) or Reply())):
            answer, _sent, _wrote = ai.call(
                "google/gemini-3-flash-preview", "compact", brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA,
                structured_mode="json_object")
        self.assertEqual(answer, response)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["response_format"], {"type": "json_object"})
        self.assertNotIn("json_schema", seen[0]["response_format"])
        self.assertEqual(ai.last_usage()["structured_output_mode"], "json_object")

    def test_director_request_uses_strict_schema_completion_budget_and_reasoning_cap(self):
        response = {"theme": "Theme", "concept": "Concept", "emotional_direction": "Tension",
                    "opening_hook": "Hook", "build_up": "Build", "climax": "Climax",
                    "resolution": "End", "caption_intent": "Caption", "sequence": []}

        class Reply:
            status_code = 200
            text = ""

            def json(self):
                return {"id": "req-director", "choices": [{"message": {"content": json.dumps(response)},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        seen = []
        with patch("studio.ai.provider", return_value="openrouter"), \
             patch("studio.ai.base_url", return_value="https://openrouter.ai/api/v1"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", side_effect=lambda url, **kwargs: (seen.append(kwargs["json"]) or Reply())):
            ai.call("google/gemini-3.1-pro-preview", "compact", brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA,
                    max_output_tokens=4096, structured_mode="json_schema",
                    reasoning={"max_tokens": 512, "exclude": True})
        self.assertEqual(seen[0]["max_completion_tokens"], 4096)
        self.assertEqual(seen[0]["reasoning"], {"max_tokens": 512, "exclude": True})
        self.assertEqual(seen[0]["response_format"]["type"], "json_schema")

    def test_json_object_http_400_is_not_retried(self):
        class Reply:
            status_code = 400
            text = '{"error":{"message":"schema mode is not accepted"}}'

            def json(self):
                return {"error": {"message": "schema mode is not accepted"}}

        seen = []
        with patch("studio.ai.provider", return_value="openrouter"), \
             patch("studio.ai.base_url", return_value="https://openrouter.ai/api/v1"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", side_effect=lambda url, **kwargs: (seen.append(kwargs["json"]) or Reply())):
            with self.assertRaises(ai.AIError) as raised:
                ai.call("google/gemini-3-flash-preview", "compact",
                        brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA, structured_mode="json_object")
        self.assertIn("HTTP 400", str(raised.exception))
        self.assertEqual(len(seen), 1)

    def test_transport_malformed_json_is_rejected_locally(self):
        class Reply:
            status_code = 200
            text = ""

            def json(self):
                return {"id": "req-malformed", "choices": [{"message": {"content": "{not-json"},
                         "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}

        with patch("studio.ai.provider", return_value="openrouter"), \
             patch("studio.ai.base_url", return_value="https://openrouter.ai/api/v1"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", return_value=Reply()):
            with self.assertRaises(ai.Unreadable):
                ai.call("google/gemini-3-flash-preview", "compact",
                        brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA, structured_mode="json_object")

    def test_stage_budget_plan_uses_distinct_payload_limits_and_blocks_oversize_text(self):
        options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2})
        plan = cinematic._director_budget_plan(
            {"dir": tempfile.gettempdir()}, options,
            request_previews={
                "discovery": {"model": options["discovery_model"], "prompt": "discovery", "images": [b"x"],
                              "output_token_limit": 1024, "max_input_tokens": 12_000},
                "director": {"model": options["director_model"], "prompt": "director", "images": [],
                             "output_token_limit": 2048, "max_input_tokens": 20_000},
            })
        self.assertEqual(plan["status"], "AVAILABLE")
        self.assertEqual(plan["requests"]["discovery"]["output_tokens"], 1024)
        self.assertEqual(plan["requests"]["director"]["output_tokens"], 2048)
        self.assertEqual(plan["output_token_limits"], {"discovery": 1024, "director": 2048})
        blocked = cinematic.ai_budget.estimate_request(
            options["discovery_model"], "x" * 36_001, 1024, max_input_tokens=12_000)
        self.assertEqual(blocked["status"], "NOT_AVAILABLE")
        self.assertEqual(blocked["reason"], "text_input_limit_exceeded")

    def test_provider_contracts_use_native_structured_output_without_fallback(self):
        discovery = {"recommendations": [{"event_id": "event-1", "score": 80,
                                           "story_score": 80, "visual_score": 80, "reason": "x"}]}

        class Reply:
            status_code = 200
            text = ""

            def json(self):
                return {"id": "req-1", "provider": "mock-provider",
                        "choices": [{"message": {"content": json.dumps(discovery)},
                                     "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 12, "completion_tokens": 8,
                                  "completion_tokens_details": {"reasoning_tokens": 3}}}

        seen = []
        with patch("studio.ai.provider", return_value="openrouter"), \
             patch("studio.ai.base_url", return_value="https://openrouter.ai/api/v1"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", side_effect=lambda url, **kwargs: (seen.append(kwargs["json"]) or Reply())):
            answer, sent, wrote = ai.call("google/gemini-test", "compact", brain.CINEMATIC_DISCOVERY_SCHEMA)
        request = seen[0]
        response_format = request["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertEqual(response_format["json_schema"]["name"], "peakcut_discovery_response")
        self.assertTrue(request["provider"]["require_parameters"])
        self.assertEqual(answer, discovery)
        self.assertEqual((sent, wrote), (12, 8))
        self.assertEqual(ai.last_usage()["finish_reason"], "stop")
        self.assertEqual(ai.last_usage()["provider_request_id"], "req-1")
        self.assertEqual(ai.last_usage()["reasoning_tokens"], 3)

    def test_gemini_gets_its_supported_schema_shape_and_no_json_fallback(self):
        response = {"recommendations": [{"event_id": "event-1", "score": 80,
                                           "story_score": 80, "visual_score": 80, "reason": "x"}]}

        class Reply:
            status_code = 200
            text = ""

            def json(self):
                return {"responseId": "gem-1", "candidates": [{"content": {"parts": [
                    {"text": json.dumps(response)}]}, "finishReason": "STOP"}],
                        "usageMetadata": {"promptTokenCount": 10, "totalTokenCount": 20}}

        seen = []
        with patch("studio.ai.provider", return_value="gemini"), \
             patch("studio.ai.base_url", return_value="https://generativelanguage.googleapis.com/v1beta/models"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", side_effect=lambda url, **kwargs: (seen.append(kwargs["json"]) or Reply())):
            answer, _sent, _wrote = ai.call("gemini-test", "compact", brain.CINEMATIC_DISCOVERY_SCHEMA)
        schema = seen[0]["generationConfig"]["responseSchema"]
        item = schema["properties"]["recommendations"]["items"]
        self.assertEqual(schema["type"], "OBJECT")
        self.assertEqual(schema["properties"]["recommendations"]["type"], "ARRAY")
        self.assertEqual(item["type"], "OBJECT")
        self.assertNotIn("minimum", item["properties"]["score"])
        self.assertFalse(any(item.get("additionalProperties") is not False for item in (schema, item)))
        self.assertEqual(answer, response)

    def test_cinematic_gemini_schema_error_does_not_fallback_to_prompt_json(self):
        class Reply:
            status_code = 400
            text = '{"error":"unsupported schema"}'

            def json(self):
                return {"error": {"message": "unsupported schema"}}

        with patch("studio.ai.provider", return_value="gemini"), \
             patch("studio.ai.base_url", return_value="https://generativelanguage.googleapis.com/v1beta/models"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", return_value=Reply()) as post:
            with self.assertRaises(ai.AIError):
                ai.call("gemini-test", "compact", brain.CINEMATIC_DISCOVERY_SCHEMA)
        post.assert_called_once()

    def test_provider_transport_failure_keeps_specific_diagnostics(self):
        audit = {}
        with patch("studio.brain.config.ai_ready", return_value=True), \
             patch("studio.ai.provider", return_value="openrouter"), \
             patch("studio.ai.base_url", return_value="https://openrouter.ai/api/v1"), \
             patch("studio.ai.key", return_value="test-key"), \
             patch("studio.ai.httpx.post", side_effect=httpx.ReadTimeout("upstream timeout")):
            with self.assertRaises(RuntimeError) as raised:
                brain.ask_ai("compact", brain.CINEMATIC_DISCOVERY_SCHEMA, purpose="Director", audit=audit,
                             model_override="google/gemini-3-flash-preview", max_attempts=1)
        self.assertIn("timeout", str(raised.exception).lower())
        self.assertEqual(audit.get("error_kind"), "timeout")
        self.assertEqual(audit.get("error_type"), "ReadTimeout")
        self.assertEqual(ai.last_usage().get("error_kind"), "timeout")

    def test_mocked_two_stage_response_passes_downstream_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-mock-director-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"frame")
            events = [event()]
            scenes = [scene()]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2})
            blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, [])
            block_id = blocks[0]["id"]
            discovery_answer = {"recommendations": [{"event_id": "event-1", "score": 90,
                                                       "story_score": 90, "visual_score": 90,
                                                       "reason": "strong source event"}]}
            director_answer = {
                "theme": "A decisive moment", "concept": "Source-backed progression",
                "emotional_direction": "tension to release", "opening_hook": "The moment starts now",
                "build_up": "Pressure rises", "climax": "The decision lands", "resolution": "The line ends",
                "caption_intent": "Preserve the spoken line",
                "recommendations": [{"event_id": "event-1", "score": 91, "phase": "climax", "reason": "payoff"}],
                "sequence": [{"block_id": block_id, "phase": "climax", "reason": "payoff",
                               "transition_reason": "First source block", "required_dialogue_unit_ids": [],
                               "dialogue_text": ""}],
                "scene_order": ["event-1"], "approved_shot_ids": ["scene-1"],
                "target_shot_ids": [], "context_shot_ids": [],
            }
            calls = []
            call_options = []

            def mocked_call(_job, _options, _prompt, *, purpose, **_kwargs):
                calls.append(purpose)
                call_options.append(_kwargs)
                return (discovery_answer, "mock-discovery", 10) if "semantic montage" in purpose else (director_answer, "mock-director", 12)

            with patch("studio.cinematic._ask_ai_with_budget", side_effect=mocked_call):
                result = cinematic._ai_scene_notes(
                    {"dir": str(root), "id": "job-1"}, events, options, {}, {"title": "music"})
            self.assertEqual(calls, ["Cinematic semantic montage", "Cinematic final semantic plan"])
            self.assertEqual(result["status"], "available")
            self.assertEqual(result["director_sequence"]["status"], "PASS")
            self.assertEqual(result["recommendations"][0]["event_id"], "event-1")
            self.assertEqual(call_options[1]["reasoning"], {"effort": "low", "exclude": True})

    def test_cached_director_without_persisted_response_fails_closed(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-cached-director-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"frame")
            events = [event()]
            scenes = [scene()]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2})
            blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, [])
            discovery_answer = {"recommendations": [{"event_id": "event-1", "score": 90}]}
            fake_plan = {"status": "AVAILABLE", "max_expected_cost_usd": 0.01,
                         "requests": {"discovery": {"status": "AVAILABLE"},
                                      "director": {"status": "AVAILABLE"}}}
            with patch.object(cinematic, "_director_budget_plan", return_value=fake_plan), \
                patch.object(cinematic, "_ask_ai_with_budget", side_effect=[
                     (discovery_answer, "mock-discovery", 10),
                     ai_budget.BudgetBlocked("AI request is already accounted for in the persistent ledger")]):
                result = cinematic._ai_scene_notes(
                    {"dir": str(root), "id": "job-cached-director"}, events, options, {}, {"title": "music"})
            self.assertEqual(result["status"], "available")
            self.assertEqual(result["director_response_status"], "CACHED_RESPONSE_UNAVAILABLE")
            self.assertEqual(result["failure_kind"], "CACHED_RESPONSE_UNAVAILABLE")
            self.assertEqual(result["director_validation"]["status"], "FAIL")
            self.assertNotIn("UnboundLocalError", result.get("error", ""))

    def test_discovery_scores_are_not_revalidated_as_director_output(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-discovery-scope-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"frame")
            events = [event(f"event-{i}", f"scene-{i}", start=1.0 + 10 * i)
                      for i in range(1, 7)]
            scenes = [{**scene(f"scene-{i}"), "start": 1.0 + 10 * i,
                       "end": 6.0 + 10 * i} for i in range(1, 7)]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2})
            blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, [])
            block_id = next(b["id"] for b in blocks if b["source_event_id"] == "event-1")
            discovery = {"recommendations": [{"event_id": f"event-{i}", "score": 100 - i}
                                              for i in range(1, 7)]}
            director = {"theme": "Theme", "concept": "Concept", "emotional_direction": "Tension",
                        "opening_hook": "Hook", "build_up": "Build", "climax": "Climax",
                        "resolution": "Resolution", "caption_intent": "Caption",
                        "sequence": [{"block_id": block_id, "phase": "climax", "reason": "Payoff",
                                      "transition_reason": "First", "required_dialogue_unit_ids": []}]}
            with patch.object(cinematic, "_ask_ai_with_budget",
                              side_effect=[(discovery, "mock-discovery", 10),
                                           (director, "mock-director", 12)]):
                result = cinematic._ai_scene_notes({"dir": str(root), "id": "job-scope"},
                                                   events, options, {}, {"title": "music"})
            self.assertEqual(result["director_response_status"], "LIVE_SOURCE_BOUND", result)
            self.assertEqual(result["director_sequence"]["status"], "PASS")
            self.assertEqual(len(result["recommendations"]), 6)
            self.assertNotIn("event-6", result["director_candidate_event_ids"])

    def test_story_planning_does_not_scan_identity_tracks_or_retain_detector_payloads(self):
        story_options = {"edit_mode": "cinematic_story"}
        self.assertFalse(cinematic._target_identity_required(story_options, {}, ""))
        events = [{"id": "event-1", "start": 0, "end": 2, "shot_ids": ["scene-1"],
                   "subject_tracks": [{"observations": [{"face_embedding": [0.1] * 256}]}]}]
        scenes = [{"id": "scene-1", "start": 0, "end": 2, "duration": 2,
                   "subject_detections": [{"face_embedding": [0.1] * 256}]}]
        cinematic._prepare_planning_inputs(scenes, events, story_options)
        self.assertNotIn("subject_tracks", events[0])
        self.assertNotIn("subject_detections", scenes[0])

    def test_character_planning_keeps_identity_evidence(self):
        options = {"edit_mode": "character_edit"}
        self.assertTrue(cinematic._target_identity_required(options, {}, ""))
        events = [{"id": "event-1", "subject_tracks": [{"id": "track-1"}]}]
        scenes = [{"id": "scene-1", "subject_detections": [{"track_id": "track-1"}]}]
        cinematic._prepare_planning_inputs(scenes, events, options)
        self.assertIn("subject_tracks", events[0])
        self.assertIn("subject_detections", scenes[0])

    def test_rebuild_reuses_canonical_speech_index_before_loading_asr(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-speech-replay-") as tmp:
            source = Path(tmp) / "source.mkv"
            source.write_bytes(b"source")
            index_path = Path(tmp) / "speech-index-stage6e1-test.json"
            index = {"version": "stage6e1-canonical-speech-index-1",
                     "metadata": {"source_sha256": "source"},
                     "status": "complete", "search_scope": "full_source",
                     "timestamp_space": "source", "timeline_mapping": "not_present",
                     "source": {"duration": 2.0},
                     "build": {"status": "complete", "completed_windows": 1, "total_windows": 1},
                     "hypotheses": [{"window_id": "w1", "source_start": 0.0, "source_end": 2.0}],
                     "intervals": [], "stats": {"hypothesis_count": 1, "interval_count": 0, "word_count": 1},
                     "words": [{"w": "hello", "s": 1.0, "e": 1.4}]}
            job = {"dir": tmp, "source_path": str(source), "reuse_cached_dialogue": True}
            options = {"audio_mode": "dialogue_music", "caption_mode": "all_dialogue",
                       "caption_language": "en"}
            index["metadata"].update({"audio_track_id": "track", "language": "en",
                                      "model": {"model_id": "model"}, "algorithm_version": "algorithm",
                                      "word_normalisation_version": "normalisation"})
            with patch.object(cinematic, "_probe", return_value={"duration": 2.0, "audio_streams": []}), \
                 patch.object(cinematic, "_speech_job_context", return_value=(
                     {"duration": 2.0}, {"audio_ordinal": 0}, "en", index["metadata"])), \
                 patch.object(cinematic.speech_index, "load_full_source_index", return_value=(index_path, index)), \
                 patch("studio.transcribe.transcribe", side_effect=AssertionError("ASR must not load")):
                words, source_kind, _warnings = cinematic._extract_selected_words(
                    source, {"segments": [{"source_in": 1.0, "source_out": 1.4}]}, options, job, [])
            self.assertEqual(source_kind, "cached_full_source_speech_index")
            self.assertEqual(words[0]["w"], "hello")

    def test_source_analysis_cache_restores_full_source_speech_reference(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-source-cache-") as tmp:
            root = Path(tmp)
            source_dir = root / "source-job"
            job_dir = root / "new-job"
            source_dir.mkdir()
            job_dir.mkdir()
            metadata = {"source_sha256": "source", "audio_track_id": "track",
                        "language": "ru", "model": {"model_id": "model"},
                        "algorithm_version": "algorithm",
                        "word_normalisation_version": "normalisation"}
            (source_dir / "dialogue-search.json").write_text(json.dumps({
                "status": "complete", "search_scope": "full_source",
                "metadata": metadata}, ensure_ascii=False), encoding="utf-8")
            index_name = "speech-index-stage6e1-test.json"
            (source_dir / index_name).write_text(json.dumps({
                "version": "stage6e1-canonical-speech-index-1", "status": "complete",
                "search_scope": "full_source", "metadata": metadata,
                "source": {"duration": 120.0}, "stats": {"word_count": 1},
                "words": [{"w": "слово", "s": 1.0, "e": 1.4}],
                "intervals": []}, ensure_ascii=False), encoding="utf-8")
            source_job = {"id": "source-job", "dir": str(source_dir),
                          "source_sha256": "source"}
            job = {"id": "new-job", "dir": str(job_dir),
                   "source_sha256": "source", "user": "u_local"}
            with patch.object(cinematic, "_source_analysis_cache_job", return_value=source_job):
                cinematic._seed_source_analysis_cache(job)
            reference = job.get("_speech_index_reference")
            self.assertIsInstance(reference, dict)
            self.assertTrue(reference["full_source_search"])
            self.assertEqual(reference["metadata"], metadata)
            self.assertEqual(Path(reference["path"]), job_dir / index_name)
            self.assertTrue((job_dir / index_name).is_file())

    def test_partial_canonical_index_is_rechecked_locally_for_selected_dialogue(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-speech-partial-") as tmp:
            source = Path(tmp) / "source.mkv"
            source.write_bytes(b"source")
            metadata = {"source_sha256": "source", "audio_track_id": "track", "language": "ru",
                        "model": {"model_id": "model"}, "algorithm_version": "algorithm",
                        "word_normalisation_version": "normalisation", "cache_key": "partial"}
            job = {"dir": tmp, "source_path": str(source), "reuse_cached_dialogue": True}
            options = {"audio_mode": "dialogue_music", "caption_mode": "all_dialogue",
                       "caption_language": "ru", "audio_language": "ru"}
            with patch.object(cinematic, "_probe", return_value={
                         "duration": 2.0, "has_audio": True,
                         "audio_streams": [{"audio_ordinal": 0, "language": "rus"}]}), \
                 patch.object(cinematic, "_speech_job_context", return_value=(
                     {"duration": 2.0}, {"audio_ordinal": 0}, "ru", metadata)), \
                 patch.object(cinematic.speech_index, "load_full_source_index", return_value=None), \
                 patch.object(cinematic.speech_index, "load_matching_index",
                              side_effect=AssertionError("partial index must not be trusted")), \
                 patch.object(cinematic.media, "run"), \
                 patch.object(cinematic.media, "load_audio", return_value=b"pcm"), \
                 patch("studio.transcribe.transcribe",
                       return_value=[{"w": "новое", "s": 0.2, "e": 0.5}]) as asr:
                words, source_kind, _warnings = cinematic._extract_selected_words(
                    source, {"segments": [{"source_in": 0.8, "source_out": 1.2}]},
                    options, job, [])
            self.assertEqual(source_kind, "canonical_source_speech_index")
            self.assertEqual([row["w"] for row in words], ["новое"])
            asr.assert_called_once()

    def test_story_asr_context_merges_visual_cuts_with_a_bounded_span(self):
        self.assertEqual(
            cinematic._merge_story_asr_ranges([(10.0, 11.0), (12.5, 13.0), (16.1, 17.0), (100.0, 101.0)]),
            [(10.0, 13.0), (16.1, 17.0), (100.0, 101.0)],
        )
        self.assertEqual(
            cinematic._merge_story_asr_ranges([(0.0, 100.0), (101.0, 150.0)], max_span=120.0),
            [(0.0, 100.0), (101.0, 150.0)],
        )
        words = [{"w": "контекст", "s": 9.0, "e": 9.5},
                 {"w": "сохранённое", "s": 10.0, "e": 10.5},
                 {"w": "слово", "s": 12.0, "e": 12.4}]
        self.assertEqual(
            [row["w"] for row in cinematic._clip_story_words_to_ranges(words, [(10.0, 12.0)])],
            ["сохранённое"],
        )

    def test_story_recheck_uses_provenanced_overlapping_asr_windows(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-overlap-asr-") as tmp:
            source = Path(tmp) / "source.mkv"
            source.write_bytes(b"source")
            metadata = {"source_sha256": "source", "audio_track_id": "track", "language": "ru",
                        "model": {"model_id": "model"}, "algorithm_version": "algorithm",
                        "word_normalisation_version": "normalisation", "cache_key": "base"}
            captured = {}

            def build(*args, **kwargs):
                captured["window_seconds"] = kwargs["window_seconds"]
                captured["stride_seconds"] = kwargs["stride_seconds"]
                captured["metadata"] = args[0]
                return {"status": "complete", "build": {"status": "complete"},
                        "words": [{"w": "новое", "s": 10.0, "e": 10.4}], "hypotheses": [],
                        "intervals": []}

            options = {"audio_mode": "dialogue_music", "caption_mode": "all_dialogue",
                       "caption_language": "ru", "audio_language": "ru", "edit_mode": "cinematic_story",
                       "_force_local_asr_recheck": True,
                       "_story_asr_ranges": [{"start": 10.0, "end": 30.0}]}
            job = {"dir": tmp, "source_path": str(source)}
            with patch.object(cinematic, "_probe", return_value={"duration": 60.0, "has_audio": True}), \
                 patch.object(cinematic, "_speech_job_context", return_value=(
                     {"duration": 60.0}, {"audio_ordinal": 0}, "ru", metadata)), \
                 patch.object(cinematic.speech_index, "load_full_source_index", return_value=None), \
                 patch.object(cinematic.speech_index, "load_matching_index", return_value=None), \
                 patch.object(cinematic.speech_index, "build_from_audio", side_effect=build), \
                 patch.object(cinematic.speech_index, "atomic_write"), \
                 patch("studio.transcribe.transcribe", return_value=[]):
                words, source_kind, _warnings = cinematic._extract_selected_words(
                    source, {"segments": []}, options, job, [])
            self.assertEqual(source_kind, "bounded_story_overlap24_canonical_speech_index")
            self.assertEqual([row["w"] for row in words], ["новое"])
            self.assertEqual(captured["window_seconds"], 24.0)
            self.assertEqual(captured["stride_seconds"], 12.0)
            self.assertEqual(captured["metadata"]["selected_source_ranges"], [[10.0, 30.0]])
            self.assertTrue(captured["metadata"]["algorithm_version"].endswith("story-overlap24-stride12-v5-boundary-preserving"))

    def test_story_unit_reconciliation_uses_current_word_bounds(self):
        blocks = [{"dialogue_units": [{"complete": True, "start": 1.0, "end": 2.0,
                                        "words": [{"w": "слово", "s": 1.0, "e": 2.0}]}]}]
        cinematic._story_reconcile_unit_word_bounds(
            blocks, [{"w": "слово", "s": 1.02, "e": 1.40}])
        word = blocks[0]["dialogue_units"][0]["words"][0]
        self.assertEqual((word["s"], word["e"]), (1.02, 1.40))
        self.assertEqual((blocks[0]["dialogue_units"][0]["start"], blocks[0]["dialogue_units"][0]["end"]),
                         (1.02, 1.40))

    def test_caption_remap_keeps_word_ending_just_after_quantized_source_boundary(self):
        remapped = cinematic.remap_caption_words(
            [{"w": "граница", "s": 0.90, "e": 1.013}],
            {"segments": [{"source_in": 0.0, "source_out": 1.0, "timeline_in": 0.0,
                            "timeline_out": 1.0, "playback_speed": 1.0, "transition": {}}]},
        )
        self.assertEqual([row["w"] for row in remapped], ["граница"])

    def test_bounded_caption_cache_without_model_provenance_is_rechecked(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-caption-cache-provenance-") as tmp:
            source = Path(tmp) / "source.mkv"
            source.write_bytes(b"source")
            stat = source.stat()
            (Path(tmp) / "caption-asr-cache.json").write_text(json.dumps({
                "_meta": {"source_size": stat.st_size, "source_mtime_ns": stat.st_mtime_ns,
                          "audio_ordinal": 0, "language": "ru", "context_seconds": 1.5},
                "entries": {"ru:0:0.000:2.000": [{"w": "старое", "s": 0.9, "e": 1.2}]},
            }), encoding="utf-8")
            metadata = {"source_sha256": "source", "audio_track_id": "track", "language": "ru",
                        "model": {"model_id": "model"}, "algorithm_version": "algorithm",
                        "word_normalisation_version": "normalisation", "cache_key": "fresh"}
            job = {"dir": tmp, "source_path": str(source)}
            options = {"audio_mode": "dialogue_music", "caption_mode": "all_dialogue",
                       "caption_language": "ru", "audio_language": "ru"}
            with patch.object(cinematic, "_probe", return_value={
                         "duration": 2.0, "has_audio": True,
                         "audio_streams": [{"audio_ordinal": 0, "language": "rus"}]}), \
                 patch.object(cinematic, "_speech_job_context", return_value=(
                     {"duration": 2.0}, {"audio_ordinal": 0}, "ru", metadata)), \
                 patch.object(cinematic.speech_index, "load_full_source_index", return_value=None), \
                 patch.object(cinematic.media, "run"), \
                 patch.object(cinematic.media, "load_audio", return_value=b"pcm"), \
                 patch("studio.transcribe.transcribe",
                       return_value=[{"w": "новое", "s": 0.2, "e": 0.5}]) as asr:
                words, source_kind, warnings = cinematic._extract_selected_words(
                    source, {"segments": [{"source_in": 0.8, "source_out": 1.2}]}, options, job, [])
            self.assertEqual(source_kind, "canonical_source_speech_index")
            self.assertEqual([row["w"] for row in words], ["новое"])
            self.assertTrue(any("provenance" in warning for warning in warnings))
            asr.assert_called_once()

    def test_story_rebuild_does_not_use_bounded_legacy_caption_words(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-legacy-words-") as tmp:
            root = Path(tmp)
            (root / "words.json").write_text(json.dumps({
                "words": [{"w": "старое", "s": 1.0, "e": 1.4}]
            }), encoding="utf-8")
            job = {"dir": str(root), "options": {"edit_mode": "cinematic_story"}}
            with patch.object(cinematic, "_speech_job_context", return_value=None):
                self.assertEqual(cinematic._read_existing_dialogue(job), [])

    def test_story_captions_reuse_preplanned_canonical_words_without_segment_asr(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-story-caption-canonical-") as tmp:
            root = Path(tmp)
            canonical = [{"w": "каноническое", "s": 1.0, "e": 1.4}]
            plan = {
                "total_duration": 1.0, "semantic_status": "local_conversation",
                "semantic_timeline": {"required_dialogue_unit_ids": ["unit-1"]},
                "semantic_dialogue_units": [{"id": "unit-1", "start": 1.0, "end": 1.4,
                                              "end": 1.4, "complete": True, "words": canonical,
                                              "text": "каноническое"}],
                "segments": [{"source_id": "scene-1", "source_in": 1.0, "source_out": 1.5,
                               "timeline_in": 0.0, "timeline_out": 1.0,
                               "required_dialogue_unit_ids": ["unit-1"]}],
            }
            options = cinematic.normalize_options({"edit_mode": "cinematic_story",
                                                   "caption_mode": "all_dialogue", "caption_language": "ru",
                                                   "audio_mode": "dialogue_music"})
            options["_cinematic_story_canonical_words"] = canonical
            with patch.object(cinematic, "_extract_selected_words", side_effect=AssertionError("segment ASR must not run")), \
                 patch.object(cinematic, "_attach_vad_audio_windows", side_effect=lambda _source, _plan, _options, dialogue: dialogue), \
                 patch("studio.render.install_fonts"), patch("studio.render.build_ass", return_value=""):
                result = cinematic.prepare_captions({"dir": str(root)}, root / "source.mkv", plan, options)
            self.assertTrue(result["source"].startswith("preplanned_canonical_story_speech_index"))
            self.assertEqual(result["word_count"], 1)

    def test_local_recovery_replays_legacy_paid_response_without_reservation(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-paid-replay-") as tmp:
            root = Path(tmp)
            job = {"dir": str(root), "source_sha256": "source", "recovery_local_only": True}
            options = {"ai_budget_usd": 0.2}
            purpose, model, prompt = "Cinematic final semantic plan", "test-model", "original prompt"
            schema = brain.CINEMATIC_DIRECTOR_TRANSPORT_SCHEMA
            images = [(b"original-image", "image/jpeg")]
            provider_prompt = ai._json_object_prompt(prompt, schema)
            raw = '{"sequence": []}'
            response = json.loads(raw)
            digest = ai_budget.response_hash(response)
            key = ai_budget.BudgetLedger.request_key(provider_prompt, model, purpose, multimodal=True)
            ledger_path = root / "ai-budget-ledger.json"
            ledger = ai_budget.BudgetLedger(ledger_path, 0.2, 2048)
            reservation = ledger.reserve(request_key=key, purpose=purpose, model=model,
                                         estimated_cost_usd=0.01, multimodal=True, image_billing_available=True)
            ledger.settle(reservation["reservation_id"], status="success", actual_cost_usd=0.005,
                          response_hash=digest)
            manifest_path = root / "ai-request-director.json"
            manifest = {"status": "SUCCESS", "paid_call_made": True, "purpose": purpose,
                        "model": model, "request_key": key, "reservation_id": reservation["reservation_id"],
                        "response_hash": digest, "payload": cinematic._ai_payload_manifest(provider_prompt, images),
                        "transport": {"mode": "json_object", "schema_sha256": hashlib.sha256(
                            json.dumps(schema, ensure_ascii=False, sort_keys=True,
                                       separators=(",", ":")).encode("utf-8")).hexdigest()},
                        "audit": {"raw_response_text": raw, "raw_response_sha256": hashlib.sha256(raw.encode()).hexdigest()}}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            ledger_before, manifest_before = ledger_path.read_bytes(), manifest_path.read_bytes()
            audit = {}
            with patch.object(brain, "ask_ai") as provider:
                result = cinematic._ask_ai_with_budget(job, options, prompt, purpose=purpose, model=model,
                                                      schema=schema, images=images, audit=audit,
                                                      structured_mode="json_object")
                self.assertEqual(result, (response, model, 0))
                self.assertTrue(audit["replayed"])
                for changed_prompt, changed_images in ((prompt + " changed", images),
                                                       (prompt, [(b"changed", "image/jpeg")])):
                    with self.assertRaises(ai_budget.BudgetBlocked):
                        cinematic._ask_ai_with_budget(job, {}, changed_prompt, purpose=purpose, model=model,
                                                     schema=schema, images=changed_images, structured_mode="json_object")
                provider.assert_not_called()
            self.assertEqual(ledger_path.read_bytes(), ledger_before)
            self.assertEqual(manifest_path.read_bytes(), manifest_before)

    def test_active_story_never_calls_provider_without_persistent_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(brain, "ask_ai") as provider:
                with self.assertRaises(ai_budget.BudgetBlocked):
                    cinematic._ask_ai_with_budget(
                        {"dir": tmp}, {"edit_mode": "cinematic_story", "_active_speaker_vertical_enforced": True},
                        "prompt", purpose="Cinematic semantic montage", model="google/gemini-3.1-flash-lite")
                provider.assert_not_called()

    def test_paid_request_requires_writable_manifest_and_preserves_old_response(self):
        from studio import cinematic_ai
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = {"dir": tmp, "source_sha256": "source"}
            purpose = "Cinematic semantic montage"
            old = {"status": "SUCCESS", "paid_call_made": True, "reservation_id": "old",
                   "response": {"recommendations": []}}
            manifest = root / "ai-request-discovery.json"
            manifest.write_text(json.dumps(old), encoding="utf-8")
            cinematic_ai.write_request_artifact(job, purpose, {"status": "PENDING_RESERVATION"})
            history = list((root / "recovery-history").glob("*/ai-request-discovery.json"))
            self.assertEqual(len(history), 1)
            self.assertEqual(json.loads(history[0].read_text(encoding="utf-8")), old)
            with patch.object(cinematic_ai, "_json_write", side_effect=OSError("disk full")), \
                 patch.object(brain, "ask_ai") as provider:
                with self.assertRaises(OSError):
                    cinematic_ai.ask_with_budget(job, {"ai_budget_usd": 0.2}, "prompt", purpose=purpose,
                                                 model="google/gemini-3.1-flash-lite")
                provider.assert_not_called()

    def test_provider_failure_settles_reservation_when_failure_artifact_cannot_be_written(self):
        from studio import cinematic_ai
        with tempfile.TemporaryDirectory() as tmp:
            job = {"dir": tmp, "source_sha256": "source"}
            original_writer = cinematic_ai.write_request_artifact

            def fail_failed_artifact(current_job, purpose, payload):
                if payload.get("status") == "FAILED":
                    raise OSError("diagnostics disk full")
                return original_writer(current_job, purpose, payload)

            with patch.object(cinematic_ai, "write_request_artifact", side_effect=fail_failed_artifact), \
                 patch.object(brain, "ask_ai", side_effect=RuntimeError("provider unavailable")):
                with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
                    cinematic_ai.ask_with_budget(
                        job, {"ai_budget_usd": 0.2}, "prompt",
                        purpose="Cinematic semantic montage", model="google/gemini-3.1-flash-lite")
            ledger = json.loads((Path(tmp) / "ai-budget-ledger.json").read_text(encoding="utf-8"))
            self.assertEqual(ledger.get("reserved_usd"), 0.0)
            self.assertEqual(ledger["attempts"][-1].get("status"), "failed")
            self.assertGreater(float(ledger.get("spent_usd") or 0), 0.0)

    def test_local_recovery_never_calls_provider_on_missing_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-local-recovery-") as tmp:
            job = {"dir": tmp, "recovery_local_only": True}
            with patch.object(brain, "ask_ai") as provider:
                with self.assertRaises(ai_budget.BudgetBlocked):
                    cinematic._ask_ai_with_budget(job, {}, "prompt", purpose="Cinematic semantic montage",
                                                 model="test-model")
                provider.assert_not_called()
            self.assertFalse((Path(tmp) / "ai-budget-ledger.json").exists())

    def test_director_retry_reuses_validated_discovery_without_provider_call(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-director-only-") as tmp:
            root = Path(tmp)
            (root / "frames").mkdir()
            (root / "frames" / "frame.jpg").write_bytes(b"frame")
            events = [event()]
            scenes = [scene()]
            (root / "scene-analysis.json").write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
            blocks = cinematic_stage6d.build_semantic_blocks(events, scenes, [])
            block_id = blocks[0]["id"]
            discovery_answer = {"status": "available", "recommendations": [{
                "event_id": "event-1", "score": 90, "story_score": 90, "visual_score": 90,
                "reason": "source-backed discovery"
            }]}
            director_answer = {
                "theme": "A decisive moment", "concept": "Source-backed progression",
                "emotional_direction": "tension to release", "opening_hook": "The moment starts now",
                "build_up": "Pressure rises", "climax": "The decision lands", "resolution": "The line ends",
                "caption_intent": "Preserve the spoken line",
                "recommendations": [{"event_id": "event-1", "score": 91, "phase": "climax", "reason": "payoff"}],
                "sequence": [{"block_id": block_id, "phase": "climax", "reason": "payoff",
                               "transition_reason": "First source block", "required_dialogue_unit_ids": [],
                               "dialogue_text": ""}],
                "scene_order": ["event-1"], "approved_shot_ids": ["scene-1"],
                "target_shot_ids": [], "context_shot_ids": [],
            }
            options = cinematic.normalize_options({"ai_mode": "enabled", "director_budget_usd": 0.2,
                                                   "director_budget_permission": True})
            options["_director_retry_only"] = True
            discovery_answer["ai_cache_key"] = cinematic._ai_cache_key(options)
            discovery_answer["discovery_model"] = options["discovery_model"]
            discovery_answer["discovery_candidate_event_ids"] = ["event-1"]
            discovery_answer["attempts"] = [{"stage": "discovery", "status": "success"}]
            discovery_answer["semantic_blocks"] = [{"huge_report": "x" * 1000000}]
            options["_cached_discovery_notes"] = discovery_answer
            (root / "ai-request-discovery.json").write_text(json.dumps({
                "status": "SUCCESS", "model": options["discovery_model"],
                "paid_call_made": True, "response_hash": "saved-discovery-hash"
            }), encoding="utf-8")
            calls = []
            prompts = []

            def mocked_call(_job, _options, _prompt, *, purpose, **_kwargs):
                calls.append(purpose)
                prompts.append(_prompt)
                return director_answer, "mock-director", 12

            with patch.object(cinematic, "_ask_ai_with_budget", side_effect=mocked_call):
                result = cinematic._ai_scene_notes(
                    {"dir": str(root), "id": "job-director-only"}, events, options, {}, {"title": "music"})
            self.assertEqual(calls, ["Cinematic final semantic plan"])
            self.assertLess(len(prompts[0].encode("utf-8")), 20000)
            self.assertEqual(result["attempts"][0]["status"], "reused")
            self.assertEqual(result["director_response_status"], "LIVE_SOURCE_BOUND")
            self.assertEqual(result["director_sequence"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
