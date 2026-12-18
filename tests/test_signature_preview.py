"""Focused native Signature browser-preview contract checks."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from studio import cinematic


class SignaturePreviewTests(unittest.TestCase):
    def test_cache_key_binds_approved_native_texture_contract(self):
        spec = cinematic.signature_preview_spec()
        self.assertEqual(spec["renderer"], "peakcut-signature-v4")
        self.assertEqual(spec["texture_style"], "chipped_ink_clustered_c")
        self.assertEqual(spec["texture_profile"], "light_slow")
        self.assertEqual(spec["texture_coverage"], .03)
        self.assertEqual(spec["texture_update_rate"], 10.0)
        self.assertEqual(len(cinematic.signature_preview_cache_key()), 64)
        self.assertEqual(spec["rows"][-1]["e"], 5.10)

    def test_cache_is_content_addressed_and_reused(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-signature-preview-cache-") as directory:
            cache_dir = Path(directory)

            def fake_render(output):
                output.write_bytes(b"native-preview")
                return {"status": "PASS", "engine": "rgba_stream"}

            with patch.object(cinematic, "SIGNATURE_PREVIEW_CACHE_DIR", cache_dir), \
                    patch.object(cinematic, "_render_signature_v4_preview", side_effect=fake_render) as render:
                first = cinematic.signature_preview()
                second = cinematic.signature_preview()
            self.assertEqual(first["cache_status"], "created")
            self.assertEqual(second["cache_status"], "reused")
            self.assertEqual(render.call_count, 1)
            self.assertTrue((cache_dir / first["file"]).is_file())
            self.assertIn(first["cache_key"], first["url"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/FFprobe unavailable")
    def test_native_preview_is_transparent_vp9_and_decodes(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-signature-preview-native-") as directory:
            root = Path(directory)
            output = root / "signature-v43-preview.webm"
            report = cinematic._render_signature_v4_preview(output)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["engine"], "rgba_stream")
            self.assertEqual(report["texture_style"], "chipped_ink_clustered_c")
            self.assertEqual(report["texture_coverage"], .03)
            self.assertEqual(report["texture_update_rate"], 10.0)

            probe = json.loads(subprocess.run([
                "ffprobe", "-v", "error", "-c:v", "libvpx-vp9", "-show_streams", "-of", "json", str(output),
            ], check=True, capture_output=True, text=True).stdout)
            stream = next(row for row in probe["streams"] if row.get("codec_type") == "video")
            self.assertEqual(stream["codec_name"], "vp9")
            tags = {str(key).lower(): value for key, value in (stream.get("tags") or {}).items()}
            self.assertEqual(tags.get("alpha_mode"), "1")
            self.assertEqual(stream["width"], 1080)
            self.assertEqual(stream["height"], 1920)

            composite = root / "composite.png"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "color=c=red:s=1080x1920:r=30:d=1", "-c:v", "libvpx-vp9", "-i", str(output),
                "-filter_complex", "[0:v][1:v]overlay=shortest=1:format=auto[v]",
                "-map", "[v]", "-frames:v", "1", str(composite),
            ], check=True)
            # At t=0 all preview words are still hidden. A real alpha plane
            # therefore leaves the red base visible instead of producing an
            # opaque black rectangle.
            self.assertGreater(sum(Image.open(composite).convert("RGB").getpixel((0, 0))), 150)
            subprocess.run(["ffmpeg", "-v", "error", "-c:v", "libvpx-vp9", "-i", str(output), "-f", "null", "-"], check=True)


if __name__ == "__main__":
    unittest.main()
