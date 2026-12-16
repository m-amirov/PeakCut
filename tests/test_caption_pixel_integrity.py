import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from studio import caption_pixel_integrity as cap
from studio import decoded_frame_evidence as decoded


class CaptionPixelIntegrityTests(unittest.TestCase):
    def overlay(self):
        layer = Image.new("RGBA", (1080,1920), (0,0,0,0))
        draw = ImageDraw.Draw(layer)
        draw.rectangle((420,800,540,850), fill=(245,245,245,255))
        draw.rectangle((555,800,620,850), fill=(255,216,77,255))
        return layer

    def test_short_word_fade_does_not_force_midpoint_probe(self):
        rows = cap.sample_indices([{"start": .06, "end": .41}], 30, 30)
        self.assertEqual(rows[0]["frame_index"], 12)
        self.assertGreater(rows[0]["time"], .12)

    def test_samples_cover_end_and_remain_bounded(self):
        rows = cap.sample_indices([{"start": i*.5, "end": (i+1)*.5} for i in range(100)], 1500, 30)
        self.assertLessEqual(len(rows), cap.MAX_GROUPS)
        self.assertEqual(rows[-1]["group_index"], 99)
        self.assertEqual(rows[0]["group_index"], 0)

    def test_samples_include_word_entrance_without_exceeding_bound(self):
        rows = cap.sample_indices([{"start": .12, "end": .41}], 30, 30,
                                  include_entrance=True)
        self.assertTrue(any(row["phase"] == "word_entrance" for row in rows))
        self.assertLessEqual(len(rows), cap.MAX_SAMPLES)

    def test_bright_background_without_ink_cannot_pass(self):
        base = np.full((960,540,3), 195, np.uint8)
        report = cap.measure_frame(base, base.copy(), self.overlay())
        self.assertEqual(report["status"], "FAIL")

    def test_unrelated_frame_cannot_pass(self):
        base = np.zeros((960,540,3), np.uint8)
        final = np.full_like(base, 245)
        self.assertEqual(cap.measure_frame(base, final, self.overlay())["status"], "FAIL")

    def test_missing_one_word_cannot_pass_full_native_layer(self):
        base_image = Image.new("RGBA", (1080,1920), (40,40,40,255))
        expected = self.overlay()
        actual_layer = Image.new("RGBA", (1080,1920), (0,0,0,0))
        ImageDraw.Draw(actual_layer).rectangle((420,800,540,850), fill=(245,245,245,255))
        actual = np.array(Image.alpha_composite(base_image, actual_layer).convert("RGB").resize((540,960), Image.Resampling.BOX))
        base = np.array(base_image.convert("RGB").resize((540,960)))
        self.assertEqual(cap.measure_frame(base, actual, expected)["status"], "FAIL")

    def test_native_alpha_composite_matches(self):
        base_image = Image.new("RGBA", (1080,1920), (40,40,40,255))
        final = np.array(Image.alpha_composite(base_image, self.overlay()).convert("RGB").resize((540,960), Image.Resampling.BOX))
        base = np.array(base_image.convert("RGB").resize((540,960)))
        self.assertEqual(cap.measure_frame(base, final, self.overlay())["status"], "PASS")

    def test_unmeasured_entrance_word_does_not_override_measured_word(self):
        self.assertEqual(cap._word_integrity([
            {"status": "PASS"}, {"status": "NOT_MEASURED"}
        ]), "PASS")
        self.assertEqual(cap._word_integrity([
            {"status": "PASS"}, {"status": "FAIL"}
        ]), "FAIL")

    def test_real_ffmpeg_positive_negative_and_stale_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, final, remux = [root / name for name in ("base.mp4", "final.mp4", "remux.mp4")]
            timeline = root / "captions-timeline.json"
            timeline.write_text("{}", encoding="utf-8")
            subprocess.run(["ffmpeg","-y","-v","error","-f","lavfi","-i","color=0x282828:s=1080x1920:r=30:d=.8".replace("d=.8","d=0.8"),
                            "-c:v","libx264","-threads","2","-pix_fmt","yuv420p",str(base)], check=True)
            layer = root / "layer.png"
            self.overlay().save(layer)
            subprocess.run(["ffmpeg","-y","-v","error","-threads","2","-i",str(base),"-i",str(layer),
                            "-filter_complex_threads","1","-filter_complex","[0:v][1:v]overlay=format=auto[v]",
                            "-map","[v]","-c:v","libx264","-threads","2","-pix_fmt","yuv420p",str(final)], check=True)
            class Renderer:
                windows = [{"start": .06,"end": .41},{"start": .42,"end": .75}]
                def frame_image(inner, timestamp):
                    return self.overlay()
            report = cap.compare(base, final, timeline, Renderer(), 24, 30)
            self.assertEqual(report["status"], "PASS", report)
            self.assertEqual(cap.verify_report(report, timeline, final)["status"], "PASS")
            self.assertEqual(cap.compare(base, base, timeline, Renderer(), 24, 30)["status"], "FAIL")
            self.assertEqual(cap.verify_report(report, timeline, base)["status"], "FAIL")
            subprocess.run(["ffmpeg","-y","-v","error","-i",str(final),"-map","0:v:0","-c","copy",str(remux)], check=True)
            self.assertEqual(decoded.video_stream_sha256(final), decoded.video_stream_sha256(remux))
            self.assertEqual(cap.verify_report(report, timeline, remux)["status"], "PASS")
            timeline.write_text('{"changed":true}', encoding="utf-8")
            self.assertEqual(cap.verify_report(report, timeline, final)["reason"], "caption_timeline_changed")


if __name__ == "__main__":
    unittest.main()
