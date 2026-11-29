"""Stage 6C.3 pixel-level regressions for adaptive foreground overlays."""
import json
import pathlib
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(ROOT))

from studio import cinematic  # noqa: E402


class ForegroundOverlayTests(unittest.TestCase):
    @staticmethod
    def _frame(canvas_w, canvas_h, foreground_w, foreground_h, center_x=0.5, center_y=0.5, old=False,
               marker=False):
        position_x = f"(W-w)/2+(0.5-{center_x:.6f})*w"
        position_y = f"(H-h)/2+(0.5-{center_y:.6f})*h"
        if old:
            x_expr = f"clip({position_x},0,W-w)"
            y_expr = f"clip({position_y},0,H-h)"
        else:
            x_expr = cinematic._ordered_clip_expression(position_x, "W", "w")
            y_expr = cinematic._ordered_clip_expression(position_y, "H", "h")
        fg = f"color=c={'gray' if marker else 'white'}:s={foreground_w}x{foreground_h}:r=1:d=1"
        if marker:
            marker_x = max(0, int(round(center_x * foreground_w - 5)))
            marker_y = max(0, int(round(center_y * foreground_h - 5)))
            fg += f",drawbox=x={marker_x}:y={marker_y}:w=10:h=10:color=white:t=fill"
        graph = f"[0:v][1:v]overlay=x='{x_expr}':y='{y_expr}':shortest=1,format=gray"
        command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                   f"color=c=black:s={canvas_w}x{canvas_h}:r=1:d=1", "-f", "lavfi", "-i", fg,
                   "-filter_complex", graph, "-frames:v", "1", "-f", "rawvideo", "pipe:1"]
        raw = subprocess.check_output(command)
        return np.frombuffer(raw, dtype=np.uint8).reshape(canvas_h, canvas_w)

    def test_ordered_bounds_keep_wide_foreground_visible(self):
        old = self._frame(320, 180, 400, 180, old=True)
        new = self._frame(320, 180, 400, 180)
        self.assertLess(float(np.mean(old > 200)), 0.01)
        self.assertGreater(float(np.mean(new > 200)), 0.99)

    def test_narrow_and_equal_foregrounds_have_expected_area(self):
        narrow = self._frame(320, 180, 160, 90)
        equal = self._frame(320, 180, 320, 180)
        self.assertAlmostEqual(float(np.mean(narrow > 200)), 0.25, delta=0.02)
        self.assertGreater(float(np.mean(equal > 200)), 0.99)

    def test_tall_foreground_and_negative_coordinates_are_visible(self):
        tall = self._frame(320, 180, 320, 300)
        self.assertGreater(float(np.mean(tall > 200)), 0.99)
        marker = self._frame(320, 180, 400, 300, center_x=0.9, center_y=0.9, marker=True)
        points = np.argwhere(marker > 220)
        self.assertGreater(len(points), 20)
        self.assertGreater(float(points[:, 1].mean()), 150)
        self.assertGreater(float(points[:, 0].mean()), 100)

    def test_character_coverage_does_not_credit_adaptive_foreground(self):
        plan = {"segments": [{"timeline_in": 0, "timeline_out": 2},
                              {"timeline_in": 2, "timeline_out": 3}]}
        rows = [{"mode": "adaptive_foreground", "target_time_coverage": 1.0},
                {"mode": "crop_dynamic", "target_time_coverage": 1.0}]
        report = cinematic.character_coverage_report(plan, rows)
        self.assertEqual(report["vertical_composition_seconds"], 1.0)
        self.assertEqual(report["adaptive_foreground_seconds"], 2.0)
        self.assertEqual(report["vertical_composition_status"], "BLOCKED")

    def test_decoded_pixel_report_rejects_blur_only_frames(self):
        with tempfile.TemporaryDirectory(prefix="pc-foreground-regression-") as tmp:
            root = pathlib.Path(tmp)
            graph = "[0:v][1:v]overlay=x='clip((W-w)/2,min(0,W-w),max(0,W-w))':y='clip((H-h)/2,min(0,H-h),max(0,H-h))':shortest=1,format=yuv420p"
            command = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=1080x1920:r=2:d=1",
                       "-f", "lavfi", "-i", "testsrc2=size=1188x668:rate=2:duration=1", "-filter_complex", graph,
                       "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(root / "sharp.mp4")]
            subprocess.run(command, check=True)
            geometry = {"visible_rectangle": {"x": 0, "y": 626, "w": 1080, "h": 668},
                        "visible_area_fraction": round(1080 * 668 / (1080 * 1920), 6)}
            plan = {"segments": [{"timeline_in": 0, "timeline_out": 1}]}
            row = {"mode": "adaptive_foreground", "source_id": "s1", "event_id": "e1",
                   "foreground_geometry": geometry}
            report = cinematic._foreground_pixel_verification(root / "sharp.mp4", plan, [row], sample_fps=2)
            self.assertEqual(report["status"], "PASS", json.dumps(report, indent=2))
            self.assertEqual(report["blur_only_frame_count"], 0)
            self.assertGreater(report["segments"][0]["geometry_visible_area_fraction"], 0.34)

            old_graph = "[0:v][1:v]overlay=x='clip((W-w)/2,0,W-w)':y='clip((H-h)/2,0,H-h)':shortest=1,format=yuv420p"
            old_command = command.copy()
            old_command[old_command.index("-filter_complex") + 1] = old_graph
            old_command[-1] = str(root / "blur-only.mp4")
            subprocess.run(old_command, check=True)
            old_report = cinematic._foreground_pixel_verification(root / "blur-only.mp4", plan, [row], sample_fps=2)
            self.assertEqual(old_report["status"], "FAIL", json.dumps(old_report, indent=2))
            self.assertGreater(old_report["blur_only_frame_count"], 0)

    def test_quality_gate_rejects_missing_foreground_evidence(self):
        with tempfile.TemporaryDirectory(prefix="pc-foreground-gate-") as tmp:
            root = pathlib.Path(tmp)
            output = root / "result.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                            "color=c=black:s=1080x1920:r=30:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            str(output)], check=True)
            plan = {"requested_duration": 1, "total_duration": 1, "source_duration": 2,
                    "edit_mode": "character_edit", "target_subject_reference": {"id": "ref"},
                    "segments": [{"source_id": "s1", "source_in": 0, "source_out": 1,
                                   "timeline_in": 0, "timeline_out": 1, "crop": {"center_x": 0.5, "center_y": 0.5}}]}
            row = {"source_id": "s1", "mode": "adaptive_foreground", "center_x": 0.5, "center_y": 0.5,
                   "trajectory": [], "target_time_coverage": 1.0,
                   "foreground_geometry": {"visible_area_fraction": 0.3}}
            (root / "render-contract.json").write_text(json.dumps({"crop_diagnostics": [row]}), encoding="utf-8")
            (root / "foreground-pixel-verification.json").write_text(
                json.dumps({"version": "cinematic-foreground-pixels-1", "status": "FAIL", "blur_only_frame_count": 1}),
                encoding="utf-8")
            gate = cinematic.quality_gate(plan, output)
            self.assertFalse(gate["checks"]["foreground_pixel_verification"])
            self.assertIn("foreground_pixel_verification", gate["technical_errors"])
            self.assertEqual(gate["technical_status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
