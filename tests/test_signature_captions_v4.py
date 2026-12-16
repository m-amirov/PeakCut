"""Focused Signature V4 contract, pixel and native RGBA-layer checks."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

from studio import cinematic
from studio import signature_captions_v4 as sig


ROOT = Path(__file__).resolve().parents[1]


class SignatureV4Tests(unittest.TestCase):
    def test_contract_uses_bundled_cyrillic_font_and_grunge_policy(self):
        self.assertEqual(sig.VERSION, "peakcut-signature-v4")
        self.assertEqual(sig.FONT, "Oswald")
        self.assertEqual(sig.FONT_FILE, "Oswald-Bold.ttf")
        self.assertEqual(sig.FONT_LICENSE, "SIL Open Font License 1.1")
        self.assertEqual(sig.FONT_LICENSE_FILE, "OFL-oswald.txt")
        self.assertEqual(sig.COLORS, {"white": "#F5F5F5", "signature_yellow": "#FFD84D"})
        self.assertEqual(sig.TEXTURE_STYLE, "chipped_ink_clustered_c")
        self.assertEqual(sig.TEXTURE_COVERAGE, .03)
        self.assertEqual(sig.TEXTURE_INTENSITY, sig.TEXTURE_COVERAGE)
        self.assertEqual(sig.TEXTURE_UPDATE_RATE, 10.0)
        self.assertEqual(sig.DEFAULT_TEXTURE_PROFILE, "light_slow")
        self.assertTrue((ROOT / "studio" / "fonts" / sig.FONT_FILE).is_file())
        self.assertTrue((ROOT / "studio" / "fonts" / sig.FONT_LICENSE_FILE).is_file())

    def test_russian_english_layout_has_variable_word_sizes_and_safe_lines(self):
        font = ImageFont.truetype(str(ROOT / "studio" / "fonts" / sig.FONT_FILE), 200)
        measure = lambda text, size: font.getlength(text) * size / 200
        rows = [
            {"w": "Длинное", "s": .10, "e": .30},
            {"w": "слово", "s": .31, "e": .52},
            {"w": "MIXED", "s": .53, "e": .72},
            {"w": "ПРИМЕР!", "s": .73, "e": 1.00},
        ]
        renderer = sig.SignatureV4Renderer(rows, 2.0, measure=measure)
        self.assertLessEqual(len(renderer.layouts[0]["lines"]), 3)
        sizes = [size for group in renderer.layouts for line in group["lines"]
                 for size in line.get("word_sizes", [])]
        self.assertGreater(len(set(sizes)), 1)
        self.assertGreater(renderer.ink_mask(.8).getbbox()[2], 0)
        self.assertGreater(renderer.glyph_cache_size, 0)

    def test_v44_single_face_is_not_ignored_and_position_stays_in_safe_area(self):
        prior = {"x": 540, "y": 1094}
        face = {"x": .34, "y": .43, "w": .32, "h": .24}
        result = sig.placement_evidence([[face]], prior, 420, 200)
        self.assertEqual(result["status"], "SAMPLED_CLEAR")
        self.assertEqual(result["max_overlap_px2"], 0)
        self.assertEqual(result["face_count"], 1)
        self.assertNotEqual(result["position"], prior)
        self.assertGreaterEqual(result["position"]["x"] - 210, 44)
        self.assertLessEqual(result["position"]["x"] + 210, 1036)
        self.assertGreaterEqual(result["position"]["y"] - 100, 240)
        self.assertLessEqual(result["position"]["y"] + 100, 1680)
        self.assertEqual(result, sig.placement_evidence([[face]], prior, 420, 200))

    def test_v44_no_face_evidence_or_no_safe_anchor_is_not_pass(self):
        missing = sig.placement_evidence([], {"x": 540, "y": 1094}, 420, 200)
        self.assertEqual(missing["status"], "NOT_MEASURED")
        self.assertIsNone(missing["max_overlap_px2"])
        blocked = sig.placement_evidence([[{"x": 0, "y": 0, "w": 1, "h": 1}]],
                                         block_width=420, block_height=200)
        self.assertEqual(blocked["status"], "OVERLAP_UNRESOLVED")
        self.assertGreater(blocked["max_overlap_px2"], 0)
        self.assertEqual(sig.placement_evidence([], block_width=1200)["status"],
                         "BLOCK_TOO_LARGE")
        self.assertEqual(sig.LAYOUT_VERSION, "reference-typography-v44")

    def test_texture_profiles_preserve_geometry_and_alpha(self):
        rows = [{"w": "ПОТЁРТОСТЬ", "s": .1, "e": .9}]
        renderers = [sig.SignatureV4Renderer(rows, 1.5, texture_profile=p)
                     for p in ("control", "moderate", "light")]
        frames = [np.asarray(r.frame_image(.45)) for r in renderers]
        self.assertEqual([r.texture_coverage for r in renderers], [.09, .06, .03])
        for r, frame in zip(renderers[1:], frames[1:]):
            self.assertEqual(r.word_positions(.45), renderers[0].word_positions(.45))
            np.testing.assert_array_equal(frame[:, :, 3], frames[0][:, :, 3])
        self.assertFalse(np.array_equal(frames[0], frames[1]))
        self.assertFalse(np.array_equal(frames[1], frames[2]))
        np.testing.assert_array_equal(
            np.asarray(sig.SignatureV4Renderer(rows, 1.5, texture_profile="control").frame_image(.45)), frames[0])
        with self.assertRaises(ValueError):
            sig.SignatureV4Renderer(rows, 1.5, texture_profile="invalid")

    def test_light_slow_default_holds_three_video_frames_and_preserves_geometry(self):
        rows = [{"w": "ПОТЁРТОСТЬ", "s": .1, "e": .9}]
        slow = sig.SignatureV4Renderer(rows, 1.5)
        fast = sig.SignatureV4Renderer(rows, 1.5, texture_profile="light")
        self.assertEqual((slow.texture_coverage, slow.texture_fps), (.03, 10.0))
        self.assertEqual((fast.texture_coverage, fast.texture_fps), (.03, 15.0))
        frames = [np.asarray(slow.frame_image(n/30)) for n in (12, 13, 14, 15)]
        np.testing.assert_array_equal(frames[0], frames[1])
        np.testing.assert_array_equal(frames[0], frames[2])
        self.assertFalse(np.array_equal(frames[0], frames[3]))
        np.testing.assert_array_equal(frames[0][:, :, 3], frames[3][:, :, 3])
        self.assertEqual(slow.word_positions(.4), fast.word_positions(.4))

    def test_texture_is_deterministic_moves_and_stays_inside_glyph_alpha(self):
        rows = [{"w": "ПОТЁРТОСТЬ", "s": .10, "e": .80}]
        a = sig.SignatureV4Renderer(rows, 1.5, seed=19).frame_image(.35)
        b = sig.SignatureV4Renderer(rows, 1.5, seed=19).frame_image(.35)
        c = sig.SignatureV4Renderer(rows, 1.5, seed=19).frame_image(.65)
        a_bytes, b_bytes, c_bytes = a.tobytes(), b.tobytes(), c.tobytes()
        self.assertEqual(a_bytes, b_bytes)
        self.assertNotEqual(a_bytes, c_bytes)
        alpha = np.asarray(a)[:, :, 3]
        ink = np.asarray(sig.SignatureV4Renderer(rows, 1.5, seed=19).ink_mask(.35))
        self.assertEqual(int(np.max(alpha[ink == 0])), 0)
        self.assertGreater(int(np.count_nonzero(alpha)), 100)

    def test_clustered_chipped_ink_moves_after_reveal_without_alpha_change(self):
        rows = [{"w": "ПОТЁРТОСТЬ", "s": .10, "e": .90}]
        renderer = sig.SignatureV4Renderer(rows, 1.5, texture_profile="control")
        a = np.asarray(renderer.frame_image(.35))
        b = np.asarray(renderer.frame_image(.65))
        np.testing.assert_array_equal(a[:, :, 3], b[:, :, 3])
        spec = renderer._active_specs(.35)[0]
        glyph = spec["glyph"]
        left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
        top = int(round(spec["y"] - glyph.outline.height / 2))
        inner = np.asarray(glyph.fill) == 255
        ac = a[top:top + glyph.fill.height, left:left + glyph.fill.width, :3]
        bc = b[top:top + glyph.fill.height, left:left + glyph.fill.width, :3]
        dark_a = (ac.max(axis=2) < 40) & inner
        dark_b = (bc.max(axis=2) < 40) & inner
        self.assertGreater(float(dark_a.sum() / inner.sum()), .02)
        self.assertLess(float(dark_a.sum() / inner.sum()), .22)
        self.assertGreater(float(np.count_nonzero(dark_a ^ dark_b) / inner.sum()), .02)
        field = renderer._ink_field
        renderer.frame_image(.7)
        self.assertIs(renderer._ink_field, field)

    def test_word_reveal_keeps_first_word_origin_fixed(self):
        rows = [
            {"w": "ПЕРВОЕ", "s": .10, "e": .35},
            {"w": "ВТОРОЕ", "s": .55, "e": .85},
        ]
        renderer = sig.SignatureV4Renderer(rows, 1.5)
        first_before = renderer.word_positions(.20)[0]
        first_after = renderer.word_positions(.70)[0]
        self.assertEqual(first_before["x"], first_after["x"])
        self.assertEqual(first_before["y"], first_after["y"])
        self.assertEqual(renderer.word_positions(.20)[1]["visible"], False)
        self.assertTrue(renderer.word_positions(.70)[1]["visible"])

    def test_final_raster_word_gaps_survive_compression_and_reveal(self):
        for phrase in (["ЗДЕСЬ", "СТРАННО"], ["У", "НИХ", "ТУТ"],
                       ["ЩЁЛКОВИСТЫЙ", "ДЛИННЕЙШЕЕ"], ["СЛЫШУ,", "КАК", "ДЕЛА"]):
            rows = [{"w": word, "s": .1 + index * .2, "e": 1.4}
                    for index, word in enumerate(phrase)]
            renderer = sig.SignatureV4Renderer(rows, 2.0)
            checked = 0
            for group in renderer._compiled:
                lines = {}
                for spec in group:
                    glyph = spec["glyph"]
                    box = glyph.outline.getbbox()
                    left = int(round(spec["x"] + glyph.outline_left - glyph.pad))
                    lines.setdefault(spec["y"], []).append((left + box[0], left + box[2]))
                for spans in lines.values():
                    spans.sort()
                    for left, right in zip(spans, spans[1:]):
                        self.assertGreaterEqual(right[0] - left[1], 12)
                        checked += 1
            if phrase == ["У", "НИХ", "ТУТ"]:
                self.assertGreater(checked, 0)
            before = renderer.word_positions(.15)[0]
            after = renderer.word_positions(1.0)[0]
            self.assertEqual((before["x"], before["y"]), (after["x"], after["y"]))

    def test_long_cyrillic_lines_keep_outline_boxes_separate(self):
        rows = [
            {"w": "ЙЁЩЦ", "s": .20, "e": 1.80},
            {"w": "ДЛИННЕЙШЕЕ", "s": .55, "e": 1.80},
            {"w": "ЩЁЛКОВИСТЫЙ", "s": .90, "e": 1.80},
            {"w": "ЦИФРОЙ", "s": 1.30, "e": 1.80},
        ]
        renderer = sig.SignatureV4Renderer(rows, 2.4)
        ranges = {}
        for spec in renderer._compiled[0]:
            line_y = round(float(spec["y"]), 4)
            glyph = spec["glyph"]
            top = int(round(spec["y"] - glyph.outline.height / 2))
            bottom = top + glyph.outline.height
            row = ranges.setdefault(line_y, [top, bottom])
            row[0], row[1] = min(row[0], top), max(row[1], bottom)
        ordered = sorted(ranges.values())
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(ordered, ordered[1:])))

    def test_policy_persists_and_v3_remains_unchanged(self):
        new = cinematic.normalize_options(cinematic.story_product_options({}))
        self.assertEqual(new["caption_render_policy"], sig.VERSION)
        v4 = cinematic.normalize_options(cinematic.story_product_options({
            "caption_render_policy": sig.VERSION,
        }))
        self.assertEqual(v4["caption_render_policy"], sig.VERSION)
        self.assertEqual(cinematic._caption_render_metadata({}, v4)["render_engine"], "rgba_stream")
        v3 = cinematic.normalize_options({
            "product_profile": cinematic.STORY_PRODUCT_PROFILE,
            "duration_mode": "adaptive",
            "caption_render_policy": "peakcut-signature-v3.1",
        })
        self.assertEqual(v3["caption_render_policy"], "peakcut-signature-v3.1")

    def test_adaptive_placement_maps_persisted_crop_evidence_without_detector(self):
        rows = [{"w": "ПРИВЕТ", "s": .10, "e": .60}, {"w": "МИР", "s": .62, "e": 1.05}]
        plan = {"total_duration": 1.2, "segments": [{
            "timeline_in": 0.0, "timeline_out": 1.2, "source_in": 0.0, "source_out": 1.2,
            "crop": {"center_x": .5, "center_y": .5, "trajectory": [
                {"time": .2, "box": {"x": .42, "y": .35, "w": .16, "h": .18}},
                {"time": .8, "box": {"x": .42, "y": .35, "w": .16, "h": .18}},
            ]},
        }]}
        source_info = {"width": 1920, "height": 1080}
        with tempfile.TemporaryDirectory(prefix="peakcut-sigv4-placement-") as directory:
            root = Path(directory)
            ass = root / "captions.ass"
            timeline = root / "captions-timeline.json"
            ass.write_text(sig.build_ass(rows, 1.2, lambda text, size: len(text) * size), encoding="utf-8")
            timeline.write_text(json.dumps({
                "words": rows, "render_policy": sig.VERSION,
                "caption_placement": {"groups": sig.default_placement_rows(rows, 1.2)},
            }, ensure_ascii=False), encoding="utf-8")
            data = json.loads(timeline.read_text(encoding="utf-8"))
            result = cinematic._smart_story_caption_placement_v4(
                plan, {}, data, ass, timeline, source_info,
            )
            self.assertIsNotNone(result)
            placement = json.loads(timeline.read_text(encoding="utf-8"))["caption_placement"]
            self.assertEqual(placement["status"], "EXISTING_SMART_REFRAME_EVIDENCE")
            self.assertNotEqual(placement["groups"][0]["position"]["y"], sig.DEFAULT_POSITION["y"])
            self.assertEqual(placement["groups"][0]["evidence"],
                             "existing_smart_reframe_source_space_to_output_space")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_native_render_plan_uses_only_v4_rgba_layer_and_keeps_audio(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-sigv4-native-") as directory:
            root = Path(directory)
            source = root / "source.mp4"
            output = root / "signature-v4.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source),
            ], check=True)
            plan = {
                "planner_version": cinematic.PLANNER_VERSION, "source_duration": 2.0, "total_duration": 2.0,
                "caption_render_policy": sig.VERSION,
                "segments": [{
                    "source_id": "v4-native", "source_in": 0.0, "source_out": 2.0,
                    "approved_source_start": 0.0, "approved_source_end": 2.0,
                    "timeline_in": 0.0, "timeline_out": 2.0, "playback_speed": 1.0,
                    "transition": {"duration": 0}, "crop": {"mode": "letterbox_safe"},
                }],
            }
            options = cinematic.normalize_options({
                "duration": 15, "music_source": "original_audio", "audio_mode": "original_audio",
                "caption_mode": "all_dialogue", "caption_language": "ru",
                "caption_render_policy": sig.VERSION, "smart_reframe": False,
            })
            job = {"dir": str(root)}
            cinematic.prepare_captions(job, source, plan, options,
                                       existing_words=[{"w": "Привет", "s": .25, "e": .70},
                                                       {"w": "МИР", "s": .78, "e": 1.20}])
            metrics = cinematic.render_plan(source, None, plan, options, output,
                                            captions_ass=root / "captions.ass")
            self.assertEqual(metrics["signature_v4"]["status"], "PASS")
            self.assertEqual(metrics["signature_v4"]["temporary_png_files"], 0)
            timeline = json.loads((root / "captions-timeline.json").read_text(encoding="utf-8"))
            contract = json.loads((root / "render-contract.json").read_text(encoding="utf-8"))
            self.assertEqual(timeline["render_engine"], "rgba_stream")
            self.assertEqual(contract["caption_renderer"], "signature_v4_rgba_stream")
            report = json.loads((root / "caption-pixel-comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "PASS", report)
            self.assertEqual(report["method"], "exact_cfr_frame_native_rgba_paired_composite")
            self.assertEqual(cinematic._verify_caption_pixels(output, root / "captions-timeline.json", "signature")["status"], "PASS")
            self.assertTrue(metrics["audio"])
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg unavailable")
    def test_actual_ffmpeg_rgba_layer_render_changes_pixels_and_decodes(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-sigv4-layer-") as directory:
            root = Path(directory)
            base = root / "base.mp4"
            output = root / "v4.mp4"
            timeline = root / "captions-timeline.json"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "color=c=black:s=1080x1920:r=30:d=1.5",
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-t", "1.5", "-shortest", "-c:v", "libx264", "-c:a", "aac",
                "-pix_fmt", "yuv420p", str(base),
            ], check=True)
            rows = [{"w": "Привет", "s": .20, "e": .55}, {"w": "WORLD", "s": .70, "e": 1.05}]
            timeline.write_text(json.dumps({
                "words": rows,
                "render_policy": sig.VERSION,
                "caption_placement": {"groups": sig.default_placement_rows(rows, 1.5)},
            }, ensure_ascii=False), encoding="utf-8")
            metrics = cinematic._render_signature_v4_layer(
                base, output, {"total_duration": 1.5}, timeline,
            )
            self.assertEqual(metrics["status"], "PASS")
            self.assertEqual(metrics["frames_rendered"], 45)
            self.assertGreater(metrics["peak_parent_rss_mb"], 0)
            self.assertGreater(metrics["peak_ffmpeg_rss_mb"], 0)
            report = cinematic._compare_caption_frames(output, base, timeline, "signature",
                                                       native_duration=1.5, native_frame_count=45)
            self.assertEqual(report["status"], "PASS", report)
            missing = cinematic._compare_caption_frames(base, base, timeline, "signature",
                                                        native_duration=1.5, native_frame_count=45)
            self.assertEqual(missing["status"], "FAIL", missing)
            subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-show_format", "-of", "json", str(output),
            ], text=True, encoding="utf-8"))
            self.assertAlmostEqual(float(probe["format"]["duration"]), 1.5, delta=0.02)
            frame = root / "frame.png"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "0.8", "-i", str(output), "-frames:v", "1", str(frame)], check=True)
            pixels = np.asarray(Image.open(frame).convert("RGB"))
            self.assertGreater(int(np.count_nonzero(pixels)), 100)


if __name__ == "__main__":
    unittest.main()
