"""Offline Agentic Editor regression coverage; no provider credentials needed."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio import agentic_editor as editor, caption_display, cinematic
from studio import signature_captions_v4 as sig
from tests.test_story_arc_whole_selection import graph_fixture


class AgenticEditorTests(unittest.TestCase):
    def setUp(self):
        self.flag = patch.dict(os.environ, {editor.FLAG: "1"})
        self.flag.start()
        self.addCleanup(self.flag.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.graph = graph_fixture()
        self.variants = [{"moment_ids": ["a", "b"]}, {"moment_ids": ["c", "d"]}]

    def packet_and_answer(self):
        packet = editor.build_packet(self.graph, self.variants)
        payload = packet["contract"]["payload"]
        candidate = payload["candidates"][0]
        first, last = candidate["sequence"][0], candidate["sequence"][-1]
        answer = {"reviews": [{"id": candidate["id"], "accepted": True, "score": 90,
                  "reason": "Complete setup and payoff",
                  "hook": payload["moments"][first]["dialogue"][0]["id"],
                  "payoff": payload["moments"][last]["dialogue"][0]["id"]}]}
        return packet, answer

    def test_feature_flag_and_source_bound_selection(self):
        with patch.dict(os.environ, {editor.FLAG: "0"}):
            self.assertFalse(editor.enabled())
            with self.assertRaises(RuntimeError):
                editor.build_packet(self.graph, self.variants)
        packet, answer = self.packet_and_answer()
        selected = editor.select(self.graph, packet, answer, count=1)
        self.assertEqual(selected["status"], "READY_FOR_NATIVE_PLANNING")
        self.assertFalse(selected["render_verified"])
        self.assertEqual(editor.select(self.graph, packet, answer, count=3)["status"], "BLOCKED")
        answer["reviews"][0]["hook"] = "invented"
        self.assertEqual(editor.select(self.graph, packet, answer, count=1)["status"], "BLOCKED")

    def test_production_whole_arc_exchange_no_provider_fallback(self):
        packet, answer = self.packet_and_answer()
        contract = packet["contract"]
        from studio import story_arc_integration
        request = {"status": "PASS", "contract": contract,
                   "prompt": story_arc_integration.dedicated_discovery_prompt(contract),
                   "schema": contract["schema"], "images": [],
                   "transport": cinematic._story_first_transport_capability()}
        job = {"dir": str(self.root)}
        graph_payload = {"graph": self.graph}
        with patch.object(cinematic, "_ask_ai_with_budget", side_effect=AssertionError("paid request")):
            first = cinematic._story_first_discovery_request(job, {}, graph_payload, request)
            self.assertEqual(first["failure_kind"], "AGENTIC_EDITOR_RESPONSE_REQUIRED")
            self.assertEqual(first["new_paid_ai_calls"], 0)
            artifact = first["agentic_editor"]
            target = self.root / artifact["answer"]
            target.write_text(json.dumps({"request_digest": "stale", "answer": answer}), encoding="utf-8")
            self.assertEqual(cinematic._story_first_discovery_request(job, {}, graph_payload, request)["status"], "BLOCKED")
            target.write_text(json.dumps({"request_digest": artifact["request_digest"], "answer": answer}), encoding="utf-8")
            result = cinematic._story_first_discovery_request(job, {}, graph_payload, request)
            self.assertEqual(result["status"], "available")
            self.assertEqual(result["new_paid_ai_calls"], 0)
            self.assertFalse(result["story_arc"]["render_verified"])

    def review(self, path, defects=()):
        return {"output_sha256": editor.file_sha256(path), "full_timeline_reviewed": True,
                "dimensions": {name: {"status": "PASS", "evidence": "test fixture"}
                               for name in editor.REVIEW_DIMENSIONS if name != "listening"},
                "defects": list(defects)}

    def test_stale_review_and_separate_acceptance(self):
        video = self.root / "output.mp4"
        video.write_bytes(b"fixture bytes")
        review = self.review(video)
        report = editor.validate_output_review(video, 32, review)
        self.assertEqual(report["status"], "REVIEW_ACCEPTED")
        self.assertEqual(report["listening_status"], "NOT_RUN")
        self.assertFalse(report["release_approved"])
        review["full_timeline_reviewed"] = False
        self.assertEqual(editor.validate_output_review(video, 32, review)["status"], "BLOCKED")
        video.write_bytes(b"changed")
        self.assertEqual(editor.validate_output_review(video, 32, review)["reason"],
                         "output_review_binding_mismatch")

    def test_repair_is_bounded_and_never_uses_stale_review(self):
        first = self.root / "first.mp4"
        first.write_bytes(b"first fixture")
        defect = {"kind": "framing", "severity": "P0", "start": 2, "end": 3,
                  "evidence": "target cropped out"}
        repaired = self.root / "repaired.mp4"
        def repair(path, defects):
            self.assertEqual(path, first)
            self.assertEqual(defects, [defect])
            repaired.write_bytes(b"new fixture")
            return repaired
        result = editor.review_and_repair(
            first, 32, review_output=lambda path: self.review(path, [defect] if path == first else []),
            repair_intervals=repair)
        self.assertEqual(result["status"], "REVIEW_ACCEPTED")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(first.read_bytes(), b"first fixture")
        result = editor.review_and_repair(first, 32, review_output=lambda path: self.review(path, [defect]),
                                          repair_intervals=lambda path, defects: path)
        self.assertEqual(result["reason"], "repair_must_preserve_previous_output")

    def test_caption_repair_cannot_modify_unrelated_interval_or_use_nan(self):
        timeline = self.root / "captions-timeline.json"
        original = {"words": [{"w": "ошибка", "s": 7.0, "e": 7.5, "word_id": "w1"}]}
        timeline.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
        defect = {"kind": "caption", "start": 2.0, "end": 3.0}
        repair = {**defect, "source_audio_verified": True,
                  "corrections": [{"word_id": "w1", "source_text": "ошибка",
                                   "display_text": "верно"}]}
        with self.assertRaisesRegex(ValueError, "caption_repair_word_outside_interval"):
            cinematic._agentic_repair_plan({"dir": str(self.root)}, {}, {}, [defect], [repair], 1)
        self.assertEqual(json.loads(timeline.read_text(encoding="utf-8")), original)
        repair["start"] = float("nan")
        with self.assertRaisesRegex(ValueError, "agentic_repair_interval_mismatch"):
            cinematic._agentic_repair_plan({"dir": str(self.root)}, {}, {}, [defect], [repair], 1)

    def test_caption_triage_does_not_invent_or_delete_words(self):
        rows = [{"w": "Я", "s": 0, "e": .2}, {"w": "Ч!", "s": .2, "e": .3},
                {"w": "В", "s": .3, "e": .4}, {"w": "ФБР", "s": .4, "e": .6}]
        report = caption_display.review_suspect_words(rows, language="ru")
        self.assertEqual([x["text"] for x in report["findings"]], ["Ч!"])
        self.assertEqual(report["automatic_rewrites"], 0)
        self.assertEqual(rows[1]["w"], "Ч!")

    def test_reference_layout_uses_compact_stable_native_block(self):
        rows = [{"w": word, "s": .1 + i*.25, "e": .3+i*.25}
                for i, word in enumerate(["ЛЕЖИТ", "В", "РУКАХ", "ЕГО", "ПОКОЛЕНИЯ"])]
        renderer = sig.SignatureV4Renderer(rows, 2)
        layout = renderer.layouts[0]
        self.assertEqual(layout["layout_version"], sig.LAYOUT_VERSION)
        self.assertLessEqual(layout["block_width"], sig.MAX_WIDTH + 4)
        self.assertLessEqual(len(layout["lines"]), 3)
        first = renderer.word_positions(.2)[0]
        later = renderer.word_positions(1.3)[0]
        self.assertEqual((first["x"], first["y"]), (later["x"], later["y"]))
        self.assertEqual(sig.TEXTURE_STYLE, "chipped_ink_clustered_c")


if __name__ == "__main__":
    unittest.main()
