"""Regression tests for process-baseline versus planner-allocation accounting."""
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from studio import cinematic, cinematic_stage6d, load


class CinematicResourceAdmissionTests(unittest.TestCase):
    def test_loaded_model_baseline_is_not_compared_with_old_absolute_cap(self):
        baseline = 2_257_010_688
        with patch.object(load, "_ram_snapshot_bytes", return_value=(8 * 1024**3, 16 * 1024**3)), \
             patch.object(load, "_active_resource_slots", 1):
            admission = load.planner_memory_limits(baseline, 1024 * 1024 * 1024)
        self.assertEqual(admission["status"], "MEASURED")
        self.assertGreater(admission["absolute_process_memory_limit_bytes"], baseline)
        self.assertGreater(admission["absolute_process_memory_limit_bytes"], 1536 * 1024 * 1024)
        self.assertEqual(admission["baseline_private_bytes"], baseline)

    def test_planner_delta_is_bounded_and_real_growth_still_blocks(self):
        baseline = 2_257_010_688
        extra = 64 * 1024 * 1024
        values = [baseline, baseline + extra // 2, baseline + extra + 1]
        with patch.object(cinematic_stage6d, "_private_memory_bytes", side_effect=values):
            budget = cinematic_stage6d.SearchBudget({
                "max_memory_bytes": extra,
                "absolute_memory_limit_bytes": baseline + extra,
                "memory_baseline_bytes": baseline,
                "max_combinations": 100,
            })
            self.assertTrue(budget.tick())
            for _ in range(14):
                self.assertTrue(budget.tick())
            self.assertFalse(budget.tick())
        self.assertIn("absolute_memory_bytes", budget.report()["limit_reasons"])
        self.assertEqual(budget.report()["baseline_private_bytes"], baseline)
        self.assertGreater(budget.report()["additional_peak_private_bytes"], 0)

    def test_story_arc_selection_does_not_return_one_local_cluster_only(self):
        def arc(start, end, ids):
            return ([{"id": value} for value in ids], {
                "event_ids": ids, "source_start": start, "source_end": end,
            })

        selected = cinematic._select_diverse_story_arcs([
            arc(100, 145, ["e1", "e2", "e3"]),
            arc(112, 150, ["e2", "e3", "e4"]),
            arc(900, 945, ["e20", "e21", "e22"]),
            arc(1800, 1845, ["e40", "e41", "e42"]),
        ], limit=3)
        self.assertEqual([row[1]["source_start"] for row in selected], [100, 900, 1800])

    def test_story_arc_selection_does_not_fill_with_overlapping_variants(self):
        def arc(start, end, ids):
            return ([{"id": value} for value in ids], {
                "event_ids": ids, "source_start": start, "source_end": end,
            })

        selected = cinematic._select_diverse_story_arcs([
            arc(100, 145, ["e1", "e2", "e3"]),
            arc(112, 150, ["e2", "e3", "e4"]),
            arc(130, 170, ["e3", "e4", "e5"]),
        ], limit=3)
        self.assertEqual([row[1]["source_start"] for row in selected], [100])

    def test_batch_exclusions_use_completed_child_source_union(self):
        with tempfile.TemporaryDirectory() as root:
            child_dir = Path(root) / "child"
            child_dir.mkdir()
            (child_dir / "edit-plan.json").write_text(json.dumps({
                "segments": [
                    {"source_in": 10.0, "source_out": 12.0},
                    {"source_in": 11.9, "source_out": 15.0},
                    {"source_in": 30.0, "source_out": 31.0},
                ]
            }), encoding="utf-8")
            current = {"id": "child-2", "user": "u_local", "status": "queued",
                       "effective_options": {"batch_id": "batch-1"}, "dir": root}
            completed = {"id": "child-1", "user": "u_local", "status": "done",
                         "effective_options": {"batch_id": "batch-1"}, "dir": str(child_dir)}
            with patch.object(cinematic, "_jobs", {current["id"]: current, completed["id"]: completed}):
                ranges = cinematic._batch_completed_source_intervals(current)
            self.assertEqual(ranges, [
                {"start": 10.0, "end": 15.0, "source": "completed_batch_child"},
                {"start": 30.0, "end": 31.0, "source": "completed_batch_child"},
            ])

    def test_audio_balance_retry_is_one_measured_gain_adjustment(self):
        with tempfile.TemporaryDirectory() as root:
            job = {"id": "child", "user": "u_local", "dir": root}
            (Path(root) / "audio-metrics.json").write_text(json.dumps({
                "speech_music_balance": {"active_speech_minus_music_db": 10.8}
            }), encoding="utf-8")
            gate = {"technical_errors": ["speech_music_balance"]}
            options = {"music_volume_db": -5.5}
            with patch.object(cinematic, "_save_job"):
                retry = cinematic._adaptive_music_balance_retry(job, options, gate)
            self.assertIsNotNone(retry)
            self.assertEqual(options["music_volume_db"], -2.7)
            self.assertEqual(retry["attempts"], 1)
            self.assertIsNone(cinematic._adaptive_music_balance_retry(job, options, gate))


if __name__ == "__main__":
    unittest.main()
