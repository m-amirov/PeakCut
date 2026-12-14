"""Stage 6B.5 narrow contract regressions (no model, no network)."""
import importlib.util
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("cinematic_contract", ROOT / "studio" / "cinematic_contract.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


class ContractTests(unittest.TestCase):
    def test_crop_formula_pixels(self):
        # Landscape source, subject near the left. A percent-of-travel crop
        # would shift the subject away from the desired centre.
        width, height = 320, 180
        target_w, target_h = 90, 160
        x, y = 52, 90
        graph = (f"drawbox=x={x-5}:y={y-5}:w=11:h=11:color=white:t=fill,"
                 + c.crop_filter(x/width, y/height, target_w, target_h))
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "color=black:s=320x180:r=1:d=1", "-vf", graph + ",format=gray", "-frames:v", "1",
                    "-threads", "1", "-f", "rawvideo", "pipe:1"])
        points = [(i % target_w, i // target_w) for i, v in enumerate(raw) if v > 200]
        self.assertTrue(points)
        self.assertLessEqual(abs(sum(p[0] for p in points)/len(points)-target_w/2), 2)
        self.assertLessEqual(abs(sum(p[1] for p in points)/len(points)-target_h/2), 2)

    def test_crop_trajectory_is_dynamic(self):
        graph = c.crop_filter_trajectory([
            {"time": 10.0, "center_x": .25, "center_y": .5},
            {"time": 11.0, "center_x": .75, "center_y": .5},
        ], source_in=10.0, playback_speed=1.0, width=90, height=160)
        self.assertIn("if(gte(t,0.000000)*lt(t,1.000000)", graph)
        self.assertIn("0.25000000", graph)
        self.assertIn("0.75000000", graph)

    def test_cut_before_does_not_pan_through_empty_space(self):
        graph = c.crop_filter_trajectory([
            {"time": 10.0, "center_x": .25, "center_y": .5},
            {"time": 11.0, "center_x": .75, "center_y": .5, "cut_before": True},
        ], source_in=10.0, playback_speed=1.0, width=90, height=160)
        self.assertIn("if(gte(t,0.000000)*lt(t,1.000000),0.25000000", graph)
        self.assertNotIn("0.25000000+(0.75000000-0.25000000)", graph)

    def test_duplicate_boundary_timestamp_prefers_explicit_cut_marker(self):
        graph = c.crop_filter_trajectory([
            {"time": 10.0, "center_x": .25, "center_y": .5},
            {"time": 10.0, "center_x": .75, "center_y": .5, "cut_before": True},
            {"time": 11.0, "center_x": .75, "center_y": .5},
        ], source_in=10.0, playback_speed=1.0, width=90, height=160)
        self.assertIn("0.75000000", graph)
        self.assertNotIn("0.25000000", graph)
        self.assertNotIn("0.25000000+(0.75000000-0.25000000)", graph)

    def test_long_crop_trajectory_is_accepted_by_ffmpeg(self):
        points = [{"time": 10.0 + i / 6, "center_x": .25 + i / 240,
                   "center_y": .5} for i in range(90)]
        graph = c.crop_filter_trajectory(points, source_in=10.0, playback_speed=1.0,
                                         width=90, height=160)
        subprocess.check_call(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                               "color=black:s=180x320:r=30:d=1", "-vf", graph,
                               "-frames:v", "1", "-threads", "1", "-f", "null", "-"])

    def test_moving_crop_safety_is_per_frame(self):
        points = [{"center_x": .3, "center_y": .5, "box": {"x": .24, "y": .2, "w": .12, "h": .3}},
                  {"center_x": .7, "center_y": .5, "box": {"x": .64, "y": .2, "w": .12, "h": .3}}]
        self.assertTrue(c.trajectory_crop_safe(points, 1920, 1080))
        self.assertFalse(c.trajectory_crop_safe([{**points[0], "box": {"x": .0, "y": .2, "w": .5, "h": .3}}], 1920, 1080))

    def test_static_fallback_rejects_subject_loss_at_first_frame(self):
        # A centre inside the source is not safe when the first sampled face
        # starts far to the left.  This is the exact failure mode that used to
        # turn a moving path into an unsafe average anchor.
        points = [{"time": 0.0, "center_x": .20, "center_y": .5,
                   "box": {"x": .15, "y": .25, "w": .08, "h": .24}},
                  {"time": 1.0, "center_x": .50, "center_y": .5,
                   "box": {"x": .46, "y": .25, "w": .08, "h": .24}}]
        self.assertFalse(c.static_crop_safe(points, .50, .50, 1920, 1080))
        self.assertTrue(c.static_crop_safe(points[:1], .20, .50, 1920, 1080))
        graph = ("drawbox=x=288:y=300:w=154:h=300:color=white:t=fill,"
                 "scale=1080:1920:force_original_aspect_ratio=increase,"
                 + c.crop_filter(.50, .50))
        raw = subprocess.check_output(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                       "color=black:s=1920x1080:r=1:d=1", "-vf", graph,
                                       "-frames:v", "1", "-f", "rawvideo", "pipe:1"])
        self.assertEqual(sum(value > 200 for value in raw), 0)

    def test_large_edge_face_can_use_bounded_trajectory_without_stale_fallback(self):
        points = [{"center_x": .5, "center_y": .5,
                   "box": {"x": .55, "y": .0, "w": .18, "h": .55}},
                  {"center_x": .35, "center_y": .5,
                   "box": {"x": .32, "y": .02, "w": .16, "h": .52}}]
        fitted = c.fit_crop_trajectory(points, 1280, 536)
        self.assertIsNotNone(fitted)
        self.assertTrue(c.trajectory_crop_safe(fitted, 1280, 536))
        self.assertNotEqual(fitted[0]["center_x"], points[0]["center_x"])

    def test_safe_crop_union(self):
        boxes = [{"x": x, "y": .25, "w": .08, "h": .16} for x in (.12, .17, .20)]
        center = c.safe_face_center(boxes, 1920, 1080)
        self.assertIsNotNone(center)
        half = (1080/1920)/(1920/1080)/2
        for box in boxes:
            self.assertLessEqual(center[0]-half, box["x"])
            self.assertGreaterEqual(center[0]+half, box["x"]+box["w"])
        self.assertIsNone(c.safe_face_center([boxes[0], {**boxes[0], "x": .8}], 1920, 1080))
        self.assertIsNone(c.safe_face_center([], 1920, 1080))

    def test_multi_subject_composition_union_is_conservative(self):
        points = c.merge_tracking_boxes([
            {"time": 1.0, "box": {"x": .30, "y": .20, "w": .08, "h": .20}, "confidence": .9},
            {"time": 1.0, "box": {"x": .40, "y": .22, "w": .08, "h": .18}, "confidence": .8},
            {"time": 2.0, "box": {"x": .30, "y": .20, "w": .08, "h": .20}, "confidence": .85},
        ])
        self.assertEqual(len(points), 2)
        self.assertEqual(points[0]["track_count"], 2)
        self.assertAlmostEqual(points[0]["box"]["x"], .30)
        self.assertAlmostEqual(points[0]["box"]["w"], .18)
        self.assertTrue(c.trajectory_crop_safe(points, 1920, 1080))

    def test_duration_and_missing_tail(self):
        self.assertTrue(c.duration_matches(c.stream_duration({"duration": "30.000"}), 30, 2/30))
        self.assertFalse(c.duration_matches(c.stream_duration({"duration": "27.100"}), 30, 2/30))
        self.assertFalse(c.duration_matches(None, 30, 2/30))
        self.assertAlmostEqual(c.stream_duration({"tags": {"DURATION": "02:35:17.248000000"}}), 9317.248, places=3)
        self.assertAlmostEqual(c.stream_duration({"duration_ts": "1440000", "time_base": "1/48000"}), 30)

    def test_ass_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "captions.ass"
            p.write_text("[Script Info]\n[Events]\n", encoding="utf-8")
            self.assertEqual(c.ass_dialogue_count(p), 0)
            p.write_text("[Events]\nDialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,Привет\n", encoding="utf-8")
            self.assertEqual(c.ass_dialogue_count(p), 1)

    def test_merge_speech(self):
        result = c.merge_speech_windows([(0.1, 0.3), (0.45, 0.7), (1.8, 2.2)], 2.0)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result[0][0], .02)
        self.assertAlmostEqual(result[0][1], .78)
        self.assertAlmostEqual(result[1][1], 2.0)


    def test_mixed_sample_rate_audio_timeline(self):
        # AAC source + sparse speech windows + intentional silence + normalization.
        # The old filter graph returned 5.8 s instead of 6 s on FFmpeg 7.1.5.
        import json
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "source.m4a"
            out = pathlib.Path(tmp) / "result.m4a"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=440:sample_rate=22050:duration=6", "-c:a", "aac", str(src)], check=True)
            fmt = c.canonical_audio()
            fit = c.fit_audio_segment(2)
            filters = []
            for i in range(2):
                filters.append(f"[{i}:a]{fmt},atempo=1,asetpts=N/SR/TB,atrim=start=0.27:end=0.93,"
                               f"asetpts=N/SR/TB,adelay=270:all=1[d{i}];[d{i}]{fmt},{fit}[a{i}]")
            filters.append(f"anullsrc=r=48000:cl=stereo,{fmt},{fit}[a2]")
            filters.append("[a0][a1]concat=n=2:v=0:a=1[ax1];[ax1][a2]concat=n=2:v=0:a=1[ax2]")
            filters.append(f"[ax2]{c.normalized_audio()}[aout]")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-t", "2", "-i", str(src), "-ss", "2", "-t", "2", "-i", str(src),
                            "-filter_complex", ";".join(filters), "-map", "[aout]", "-t", "6", "-c:a", "aac", "-ac", "2", str(out)], check=True)
            probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out)]))
            self.assertTrue(c.duration_matches(c.stream_duration(probe["streams"][0]), 6, 2/30))
            self.assertEqual(probe["streams"][0]["sample_rate"], "48000")
            self.assertEqual(probe["streams"][0]["channels"], 2)


    def test_original_audio_loudnorm_keeps_samples(self):
        # Three fully audible AAC intervals, with the same rate and duration
        # as the Original Audio fixture. No intentional silent segments and
        # no final padding. The previous graph can output 3.75s instead of 15s.
        import array
        import json
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "source.m4a"
            out = pathlib.Path(tmp) / "original.m4a"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            "sine=frequency=220:sample_rate=22050:duration=16.5",
                            "-c:a", "aac", str(src)], check=True)
            cmd = ["ffmpeg", "-y", "-v", "error"]
            filters = []
            for i, start in enumerate((0, 5.5, 11)):
                cmd += ["-ss", str(start), "-t", "5", "-i", str(src)]
                filters.append(f"[{i}:a]{c.canonical_audio()},atempo=1,asetpts=N/SR/TB,"
                               f"{c.fit_audio_segment(5)}[a{i}]")
            filters += ["[a0][a1]concat=n=2:v=0:a=1[ax1]",
                        "[ax1][a2]concat=n=2:v=0:a=1[ax2]",
                        f"[ax2]{c.normalized_audio()}[aout]"]
            subprocess.run(cmd + ["-filter_complex", ";".join(filters), "-map", "[aout]",
                                  "-t", "15", "-c:a", "aac", str(out)], check=True)
            probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams",
                                                        "-of", "json", str(out)]))["streams"][0]
            self.assertTrue(c.duration_matches(c.stream_duration(probe), 15, 2/30), probe)
            self.assertEqual(probe["sample_rate"], "48000")
            # Check actual decoded content near the end, not just container duration.
            samples = array.array("f")
            samples.frombytes(subprocess.check_output(["ffmpeg", "-v", "error", "-ss", "14",
                  "-i", str(out), "-t", "0.8", "-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1"]))
            if sys.byteorder != "little":
                samples.byteswap()
            self.assertGreaterEqual(len(samples), 6280)
            self.assertGreater(sum(x*x for x in samples)/len(samples), 0.0001)

    def test_final_audio_policy_keeps_true_peak_headroom(self):
        graph = c.normalized_audio()
        self.assertIn("loudnorm=I=-14:TP=-1.0", graph)
        self.assertIn("alimiter=level=false:limit=-1dB", graph)


if __name__ == "__main__":
    unittest.main()
