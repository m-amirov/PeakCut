"""Bounded Stage 6C FFmpeg integration: retained speech, music and artifacts."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from studio import cinematic  # noqa: E402


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    print("PASS", label)


with tempfile.TemporaryDirectory(prefix="peakcut-cinematic-6c-") as temp:
    root = Path(temp)
    source = root / "source.mp4"
    music = root / "music.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "4", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", "-ac", "2", "-shortest", str(source)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=880:sample_rate=48000",
                    "-t", "5", "-ac", "2", str(music)], check=True)
    plan = {"planner_version": cinematic.PLANNER_VERSION, "source_duration": 4, "total_duration": 4,
            "segments": [
                {"source_id": "s0", "source_in": 0, "source_out": 2, "timeline_in": 0, "timeline_out": 2,
                 "playback_speed": 1.0, "music_phase": "hook", "transition": {"duration": 0}, "crop": {"mode": "letterbox_safe"}},
                {"source_id": "s1", "source_in": 2, "source_out": 4, "timeline_in": 2, "timeline_out": 4,
                 "playback_speed": 1.0, "music_phase": "climax", "transition": {"duration": 0}, "crop": {"mode": "letterbox_safe"}},
            ]}
    options = cinematic.normalize_options({"duration": 15, "music_source": "library", "audio_mode": "dialogue_music",
                                           "audio_language": "ru", "audio_track_index": 0, "caption_mode": "all_dialogue",
                                           "caption_language": "ru", "smart_reframe": True})
    job = {"dir": str(root)}
    words = [{"w": "Гай", "s": 0.35, "e": 0.75}, {"w": "говорит.", "s": 0.78, "e": 1.15},
             {"w": "Я вернусь.", "s": 2.25, "e": 2.9}]
    caption = cinematic.prepare_captions(job, source, plan, options, existing_words=words)
    output = root / "result.mp4"
    metrics = cinematic.render_plan(source, music, plan, options, output, captions_ass=root / "captions.ass")
    check("dialogue music render has requested components", metrics["audio"] and (root / "dialogue-component.wav").is_file() and
          (root / "music-component.wav").is_file() and (root / "audio-metrics.json").is_file())
    audio_data = json.loads((root / "audio-metrics.json").read_text())
    check("component metrics retain speech priority disclosure", audio_data["speech_priority"]["intelligibility"] == "NOT_VERIFIED_BY_RMS")
    check("dialogue and music stems come from the final filter graph",
          audio_data["stems"]["speech_component"]["graph"] == "same-final-filter-graph" and
          audio_data["stems"]["music_component"]["graph"] == "same-final-filter-graph")
    check("captions are sourced from retained dialogue", caption["retained_dialogue_words"] == 3 and "Гай" in (root / "captions.srt").read_text(encoding="utf-8"))
    check("crop and contact-sheet diagnostics are written", (root / "crop-diagnostics.json").is_file() and (root / "contact-sheet.jpg").is_file())
    probe = cinematic._probe(output)
    check("video and audio streams preserve the exact short timeline", cinematic.cinematic_contract.duration_matches(probe["video_duration"], 4.0, cinematic.DURATION_TOLERANCE) and
          cinematic.cinematic_contract.duration_matches(probe["audio_duration"], 4.0, cinematic.DURATION_TOLERANCE))
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)
    check("final MP4 fully decodes", True)
