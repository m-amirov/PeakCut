import io
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from studio import cinematic, movie_story_graph, story_arc_integration


SOURCE = "c" * 64


def blocks(count=3, repeated=False):
    result = []
    for index in range(count):
        start = float(index * 100)
        text = "План отвлечения полиции" if repeated else f"Момент {index + 1} развязка"
        unit = {"id": f"u{index + 1}", "start": start, "end": start + 10,
                "text": text, "complete": True}
        result.append({"id": f"b{index + 1}", "source_event_id": f"e{index + 1}",
                       "source_connected": True,
                       "source_intervals": [{"source_id": f"s{index + 1}",
                                             "start": start, "end": start + 10}],
                       "dialogue_units": [unit]})
    return result


def proof():
    return {"status": "PASS", "source_sha256": SOURCE,
            "provenance_origin": "test_full_source_index_proof"}


class StoryArcIntegrationTests(unittest.TestCase):
    def test_graph_requires_full_source_provenance(self):
        rows = blocks()
        result = story_arc_integration.build_production_graph(
            blocks=rows, canonical_units=[row["dialogue_units"][0] for row in rows],
            source_sha256=SOURCE, source_duration=400,
            full_source_provenance={"status": "NOT_AVAILABLE"})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertIsNone(result["graph"])

    def test_real_frame_bytes_are_verified_before_visual_admission(self):
        rows = blocks()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = io.BytesIO()
            Image.new("RGB", (12, 12), (40, 80, 120)).save(output, format="PNG")
            (root / "frame.png").write_bytes(output.getvalue())
            result = story_arc_integration.build_production_graph(
                blocks=rows, canonical_units=[row["dialogue_units"][0] for row in rows],
                source_sha256=SOURCE, source_duration=400, full_source_provenance=proof(),
                source_root=root, frame_refs=[{"id": "f1", "path": "frame.png", "time": 5}])
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["visual_evidence"]["accepted_count"], 1)
        self.assertEqual(result["visual_evidence"]["rejected"], [])
        self.assertEqual(result["graph"]["visual_evidence"]["accepted_count"], 1)

    def test_story_first_uses_exact_far_apart_moments_and_existing_inputs(self):
        rows = blocks()
        graph_payload = story_arc_integration.build_production_graph(
            blocks=rows, canonical_units=[row["dialogue_units"][0] for row in rows],
            source_sha256=SOURCE, source_duration=400, full_source_provenance=proof())
        discovery = story_arc_integration.discovery_contract(
            graph_payload["graph"], max_packets=2, max_moments=8, max_bytes=14000)
        self.assertIn("enum", discovery["schema"]["items"]["properties"]["relation"])
        self.assertEqual(discovery["transport_schema"]["maxItems"], 12)
        self.assertNotIn("enum", discovery["transport_schema"]["items"]["properties"]["relation"])
        augmented = story_arc_integration.augment_discovery_schema(
            {"type": "object", "required": ["recommendations"], "properties": {}}, discovery)
        self.assertIn("story_links", augmented["required"])
        self.assertNotIn("story_arc_reviews", augmented["properties"])
        self.assertNotIn("enum", augmented["properties"]["story_links"]["items"]["properties"]["relation"])
        self.assertNotIn("minimum", augmented["properties"]["story_links"]["items"]["properties"]["score"])
        prompt = story_arc_integration.story_link_prompt(discovery)
        self.assertIn("moment IDs", prompt)
        self.assertIn("never event IDs", prompt)
        self.assertIn("summed exact moment durations reaches 30-60 seconds", prompt)
        compact_default = story_arc_integration.discovery_contract(graph_payload["graph"])
        self.assertGreaterEqual(len(compact_default["packets"]["packets"]), 2)
        self.assertEqual(
            {m["id"] for packet in compact_default["packets"]["packets"]
             for m in packet["payload"]["moments"]},
            {m["id"] for m in graph_payload["graph"]["catalog"]["moments"]},
        )
        packet = discovery["packets"]["packets"][0]
        moment_rows = sorted(packet["payload"]["moments"], key=lambda row: row["start"])
        self.assertEqual(len(moment_rows), 3)
        links = []
        for left, right in zip(moment_rows, moment_rows[1:]):
            links.append({"packet_request_id": packet["payload"]["request_id"],
                          "from": left["id"], "to": right["id"],
                          "from_evidence": left["evidence_ids"][0],
                          "to_evidence": right["evidence_ids"][0],
                          "relation": "callback", "score": 90})
        result = story_arc_integration.plan_from_discovery(
            graph_payload, discovery,
            story_arc_integration.story_link_responses(discovery, {"story_links": links}))
        self.assertEqual(result["status"], "PASS")
        selected = result["selected"][0]
        self.assertEqual(selected["natural_duration_seconds"], 30)
        self.assertEqual(selected["source_span_seconds"], 210)
        converted = story_arc_integration.candidate_to_story_inputs(
            graph_payload["graph"], selected,
            [{"id": row["source_event_id"], "start": row["dialogue_units"][0]["start"],
              "end": row["dialogue_units"][0]["end"]} for row in rows], rows)
        self.assertIsNotNone(converted)
        selected_events, report = converted
        self.assertEqual([row["start"] for row in selected_events], [0.0, 100.0, 200.0])
        self.assertEqual(report["duration_selection_reason"],
                         "Sum of exact selected source moments; source gaps are omitted.")
        self.assertTrue(all(row.get("_story_unit_ids") for row in selected_events))
        solver_blocks = cinematic._story_solver_blocks(
            rows, selected_events,
            [{"id": f"s{index + 1}", "start": index * 100.0, "end": index * 100.0 + 10}
             for index in range(3)], selected_events)
        self.assertEqual([(row["source_start"], row["source_end"]) for row in solver_blocks],
                         [(0.0, 10.0), (100.0, 110.0), (200.0, 210.0)])

    def test_candidate_conversion_rejects_contiguous_source_extract(self):
        graph = {
            "catalog": {"moments": [
                {"id": "m1", "event_id": "e1", "start": 0.0, "end": 10.0},
                {"id": "m2", "event_id": "e2", "start": 10.0, "end": 20.0},
            ]},
            "evidence": {
                "m1": {"block_id": "b1", "units": [{"id": "u1", "complete": True}]},
                "m2": {"block_id": "b2", "units": [{"id": "u2", "complete": True}]},
            },
        }
        events = [{"id": "e1", "start": 0.0, "end": 10.0},
                  {"id": "e2", "start": 10.0, "end": 20.0}]
        source_blocks = [{"id": "b1", "source_event_id": "e1"},
                         {"id": "b2", "source_event_id": "e2"}]
        self.assertIsNone(story_arc_integration.candidate_to_story_inputs(
            graph, {"moment_ids": ["m1", "m2"]}, events, source_blocks))

    def test_validated_story_arc_skips_director_and_reaches_existing_local_planner(self):
        rows = blocks()
        semantic_blocks = [{**row, "id": f"block-{index + 1}",
                            "source_start": index * 100.0,
                            "source_end": index * 100.0 + 10.0}
                           for index, row in enumerate(rows)]
        events = [{"id": row["source_event_id"], "start": index * 100.0,
                   "end": index * 100.0 + 10.0, "duration": 10.0,
                   "shot_ids": [f"shot-{index + 1}"],
                   "dialogue_units": row["dialogue_units"]}
                  for index, row in enumerate(rows)]
        scenes = [{"id": f"shot-{index + 1}", "start": index * 100.0,
                   "end": index * 100.0 + 10.0, "duration": 10.0,
                   "excluded": False, "sharpness": 100,
                   "motion_intensity": 0.2, "visual_group_id": f"group-{index + 1}"}
                  for index in range(3)]
        selected = []
        intervals = []
        for index, event in enumerate(events):
            block = semantic_blocks[index]
            unit = dict(block["dialogue_units"][0])
            selected.append({**event, "_story_block_id": block["id"],
                             "_story_unit_ids": [unit["id"]],
                             "_story_units": [unit]})
            intervals.append({"id": f"moment-{index + 1}", "event_id": event["id"],
                              "start": index * 100.0, "end": index * 100.0 + 10.0})
        report = {"status": "PASS", "story_first": True,
                  "natural_duration_seconds": 30.0,
                  "selected_source_intervals": intervals,
                  "event_ids": [row["id"] for row in selected],
                  "complete_unit_ids": [row["_story_units"][0]["id"] for row in selected]}
        notes = cinematic._story_first_direct_local_plan(
            story_first_result={"calls": 1, "candidate_event_ids": [row["id"] for row in events],
                                "story_first_transport": {}, "story_first_contract": {},
                                "budget_preflight": {}, "targeted_expansion_status": "NOT_REQUESTED"},
            story_arc_result={"status": "PASS", "selected": [report]},
            story_arc_graph={}, story_arc_provenance={"status": "PASS"},
            story_arc_selected_events=selected, story_arc_selected_report=report,
            semantic_blocks=semantic_blocks, candidates=events,
            answer={"links": [{"r": "callback"}]}, model="mock-discovery", spent=0,
            audit={}, provider_usage={}, estimated=0,
            attempts=[{"stage": "discovery", "status": "success"}],
            payloads={"mode_context": {}})
        self.assertEqual(notes["director_response_status"],
                         "DIRECTOR_SKIPPED_SOURCE_BOUND_STORY_ARC")
        self.assertEqual(notes["plan_source"], "STORY_FIRST_LOCAL_PLAN")
        options = cinematic.normalize_options(cinematic.story_product_options({
            "story_arc_mode": "story_first", "story_arc_require_candidate": True,
            "director_budget_usd": 0.0, "director_budget_permission": False}))
        options["_cinematic_story_semantic_blocks"] = semantic_blocks
        plan = cinematic.make_plan(Path("direct-story-first-fixture.mkv"), {"duration": 240},
                                   scenes, options, None, None, "mocked direct story", [],
                                   ai_notes=notes, events=events)
        self.assertEqual(cinematic.validate_plan(plan, 240), [])
        self.assertEqual(plan["selected_event_ids"], [row["id"] for row in events])
        self.assertEqual(plan["total_duration"], 30.0)
        self.assertEqual(plan["director_response_status"],
                         "DIRECTOR_SKIPPED_SOURCE_BOUND_STORY_ARC")

    def test_story_first_preserves_event_envelope_between_complete_dialogue_units(self):
        semantic_blocks = []
        events = []
        scenes = []
        for index in range(3):
            start = float(index * 100)
            units = [
                {"id": f"envelope-u{index + 1}a", "start": start,
                 "end": start + 4.0, "text": "Начало сцены", "complete": True},
                {"id": f"envelope-u{index + 1}b", "start": start + 4.4,
                 "end": start + 10.0, "text": "Продолжение сцены", "complete": True},
            ]
            event_id = f"envelope-e{index + 1}"
            semantic_blocks.append({
                "id": f"envelope-b{index + 1}", "source_event_id": event_id,
                "source_connected": True, "source_start": start,
                "source_end": start + 10.0, "dialogue_units": units,
                "source_intervals": [{"source_id": f"envelope-s{index + 1}",
                                       "start": start, "end": start + 10.0}],
            })
            events.append({"id": event_id, "start": start, "end": start + 10.0,
                           "duration": 10.0, "shot_ids": [f"envelope-shot-{index + 1}"],
                           "dialogue_units": units})
            scenes.append({"id": f"envelope-shot-{index + 1}", "start": start,
                           "end": start + 10.0, "duration": 10.0, "excluded": False,
                           "sharpness": 100, "motion_intensity": 0.2,
                           "visual_group_id": f"envelope-group-{index + 1}"})
        selected = []
        intervals = []
        for index, event in enumerate(events):
            block = semantic_blocks[index]
            selected.append({**event, "_story_block_id": block["id"],
                             "_story_unit_ids": [unit["id"] for unit in block["dialogue_units"]],
                             "_story_units": [dict(unit) for unit in block["dialogue_units"]]})
            intervals.append({"id": f"envelope-moment-{index + 1}", "event_id": event["id"],
                              "start": event["start"], "end": event["end"]})
        report = {"status": "PASS", "story_first": True, "natural_duration_seconds": 30.0,
                  "selected_source_intervals": intervals,
                  "event_ids": [event["id"] for event in events],
                  "complete_unit_ids": [unit["id"] for event in selected for unit in event["_story_units"]]}
        notes = cinematic._story_first_direct_local_plan(
            story_first_result={"calls": 1, "candidate_event_ids": [event["id"] for event in events],
                                "story_first_transport": {}, "story_first_contract": {},
                                "budget_preflight": {}, "targeted_expansion_status": "NOT_REQUESTED"},
            story_arc_result={"status": "PASS", "selected": [report]},
            story_arc_graph={}, story_arc_provenance={"status": "PASS"},
            story_arc_selected_events=selected, story_arc_selected_report=report,
            semantic_blocks=semantic_blocks, candidates=events,
            answer={"links": [{"r": "callback"}]}, model="mock-discovery", spent=0,
            audit={}, provider_usage={}, estimated=0,
            attempts=[{"stage": "discovery", "status": "success"}],
            payloads={"mode_context": {}})
        options = cinematic.normalize_options(cinematic.story_product_options({
            "story_arc_mode": "story_first", "story_arc_require_candidate": True,
            "director_budget_usd": 0.0, "director_budget_permission": False}))
        options["_cinematic_story_semantic_blocks"] = semantic_blocks
        plan = cinematic.make_plan(Path("story-envelope-fixture.mkv"), {"duration": 240},
                                   scenes, options, None, None, "mocked direct story", [],
                                   ai_notes=notes, events=events)
        self.assertEqual(cinematic.validate_plan(plan, 240), [])
        self.assertEqual(plan["total_duration"], 30.0)
        self.assertEqual(plan["selected_event_ids"], [event["id"] for event in events])
        self.assertTrue(all(row["story_source_span_provenance"]["status"] == "PASS"
                            for row in plan["semantic_blocks"]))
        self.assertTrue(all(row["story_source_span_provenance"]["complete_dialogue_units_atomic"]
                            for row in plan["semantic_blocks"]))

    def test_narratively_duplicate_arcs_are_not_batch_padded(self):
        rows = blocks(6, repeated=True)
        graph = movie_story_graph.build_movie_graph(
            rows, [row["dialogue_units"][0] for row in rows],
            source_sha256=SOURCE, source_duration=800)
        moments = graph["catalog"]["moments"]
        first, second = moments[:3], moments[3:]
        candidates = []
        for group in (first, second):
            candidates.append({
                "arc_id": "arc-" + movie_story_graph.arc._digest(
                    [graph["catalog"]["catalog_digest"], [row["id"] for row in group]])[:24],
                "moment_ids": [row["id"] for row in group],
                "event_ids": [row["event_id"] for row in group],
                "selected_source_intervals": [dict(row) for row in group],
                "natural_duration_seconds": 30,
                "source_span_seconds": 210,
                "relations": ["callback", "callback"],
                "arc_type": "callback_arc", "editorial_link_score": 95,
            })
        selected = __import__("studio.story_arc_review", fromlist=["select_ranked_arcs"]).select_ranked_arcs(
            graph, candidates, limit=5)
        self.assertEqual(len(selected["arcs"]), 1)

    def test_render_provenance_hash_is_recomputed_from_current_source(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.mkv"
            source.write_bytes(b"source bytes")
            expected = hashlib.sha256(b"source bytes").hexdigest()
            self.assertEqual(cinematic._verified_source_sha(source, expected), expected)
            source.write_bytes(b"changed source bytes")
            with self.assertRaisesRegex(RuntimeError, "source SHA"):
                cinematic._verified_source_sha(source, expected)


    def test_strict_story_pilot_preserves_options_and_disables_local_fallback(self):
        raw = {"story_arc_mode": "story_first", "story_arc_require_candidate": True,
               "director_budget_usd": 0.08, "director_budget_permission": True}
        opts = cinematic.normalize_options(cinematic.story_product_options(raw))
        self.assertIs(opts["story_arc_require_candidate"], True)
        self.assertFalse(cinematic._local_story_fallback_allowed(opts))
        regular = cinematic.normalize_options(cinematic.story_product_options(
            {**raw, "story_arc_require_candidate": False}))
        self.assertFalse(cinematic._local_story_fallback_allowed(regular))
        self.assertNotEqual(cinematic._ai_cache_key(opts), cinematic._ai_cache_key(regular))

    def test_story_first_does_not_promote_contiguous_local_candidate(self):
        options = cinematic.normalize_options(cinematic.story_product_options({
            "story_arc_mode": "story_first", "director_budget_usd": 0.0,
        }))
        with patch.object(cinematic, "_story_conversation_arc_candidates", return_value=[(
                [], {"story_first": False, "speech_seconds": 30.0, "source_span_seconds": 30.0})]):
            with self.assertRaises(cinematic.InsufficientSuitableFootage) as error:
                cinematic._make_semantic_plan(
                    Path("story-first-fallback-fixture.mkv"), {"duration": 100.0}, [], [],
                    options, None, None, "", [], None)
        self.assertEqual(error.exception.diagnostics["story_first_status"], "BLOCKED_NO_SOURCE_BOUND_ARC")
        self.assertEqual(error.exception.diagnostics["fallback_policy"],
                         "FAIL_CLOSED_NO_CONTIGUOUS_SCENE_SUBSTITUTION")

    def test_scene_first_cache_key_is_unchanged_by_story_first_only_flag(self):
        base = {"story_arc_mode": "scene_first", "director_budget_usd": 0.08}
        legacy = cinematic.normalize_options(cinematic.story_product_options(
            {**base, "story_arc_require_candidate": False}))
        with_irrelevant_flag = cinematic.normalize_options(cinematic.story_product_options(
            {**base, "story_arc_require_candidate": True}))
        self.assertEqual(cinematic._ai_cache_key(legacy),
                         cinematic._ai_cache_key(with_irrelevant_flag))

    def test_discovery_packet_capacity_and_invalid_response_scope(self):
        rows = blocks()
        built = story_arc_integration.build_production_graph(
            blocks=rows, canonical_units=[row["dialogue_units"][0] for row in rows],
            source_sha256=SOURCE, source_duration=400, full_source_provenance=proof())
        contract = story_arc_integration.discovery_contract(built["graph"])
        capacity = contract["packets"]["packet_capacity"]
        self.assertTrue(any(row["duration_capable"] for row in capacity.values()))
        self.assertEqual(story_arc_integration.story_link_responses(contract, {}), {})
        self.assertEqual(story_arc_integration.story_link_responses(
            contract, {"story_links": {}}), {})
        malformed = story_arc_integration.story_link_responses(
            contract, {"story_links": [{"packet_request_id": []}]})
        self.assertTrue(all(not row["links"] for row in malformed.values()))


    def test_whole_packet_compaction_preserves_exact_request_ids(self):
        rows = blocks(6)
        built = story_arc_integration.build_production_graph(
            blocks=rows, canonical_units=[row["dialogue_units"][0] for row in rows],
            source_sha256=SOURCE, source_duration=800, full_source_provenance=proof())
        contract = story_arc_integration.discovery_contract(built["graph"])
        original = contract["packets"]["packets"]
        self.assertGreater(len(original), 1)
        narrow = story_arc_integration.restrict_discovery_contract(contract, 1)
        self.assertEqual(narrow["packets"]["packets"], original[:1])
        ids = {m["id"] for m in original[0]["payload"]["moments"]}
        self.assertEqual(narrow["covered_moment_count"], len(ids))
        self.assertFalse(ids.intersection(narrow["uncovered_moment_ids"]))
        self.assertEqual(set(narrow["packets"]["packet_capacity"]), {original[0]["payload"]["request_id"]})
        self.assertGreater(len(contract["packets"]["packets"]), 1)


if __name__ == "__main__":
    unittest.main()
