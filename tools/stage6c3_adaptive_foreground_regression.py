"""Stage 6C.3: replay the saved Stage 6C.2 plan after the foreground fix.

No discovery, Director or AI call is made here.  The saved plan, source
intervals, retained dialogue, captions and selected music are replayed into a
new sibling artifact so the previous MP4 remains immutable.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from studio import cinematic, config  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data" / "users" / "u_local" / "cinematic" / "cin-eb7789638f9243-stage6c1-guy-r11-stage6c2-global-r11"
BASELINE = ROOT / "data" / "users" / "u_local" / "cinematic" / "cin-eb7789638f9243"
OUT = OLD.with_name(OLD.name + "-stage6c3-adaptive-foreground-r2")
TRACK_ID = "trk-dc74e59b09b64b"
OLD_SHA256 = "76d8a2e5d5e51399ecca571a6463a9813af579dc21d7ffce4ac90ddaaf6663ad"


def write(path: Path, value):
    cinematic._json_write(path, value)


def _options() -> dict:
    return cinematic.normalize_options({
        "music_source": "library", "music_track_id": TRACK_ID, "audio_mode": "dialogue_music",
        "keep_original_dialogue": False, "duration": 30, "edit_mode": "character_edit", "edit_focus": "character",
        "edit_focus_text": "Гай (Guy), главный герой", "target_character": "Гай (Guy), главный герой",
        "ai_scene_selector": True, "beat_sync": True, "smart_reframe": True, "dynamic_zoom": False,
        "smooth_transitions": False, "caption_mode": "all_dialogue", "caption_language": "ru",
        "speech_volume_db": 6.0, "music_volume_db": -14.0, "ducking_depth_db": 15.0,
        "ducking_attack_ms": 35, "ducking_release_ms": 450,
    })


def _episode_seconds(plan: dict) -> dict:
    result = {}
    for segment in plan.get("segments") or []:
        event_id = str(segment.get("event_id") or "unknown")
        length = max(0.0, float(segment.get("timeline_out") or 0) - float(segment.get("timeline_in") or 0))
        result[event_id] = round(result.get(event_id, 0.0) + length, 3)
    return result


def _decode_gray(video: Path, fps: int = 2, width: int = 270, height: int = 480) -> list[np.ndarray]:
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(video), "-an", "-sn", "-vf",
                                   f"fps={fps},scale={width}:{height}:flags=bilinear,format=gray",
                                   "-f", "rawvideo", "pipe:1"])
    frame_size = width * height
    return [np.frombuffer(raw[i:i + frame_size], dtype=np.uint8).reshape(height, width).copy()
            for i in range(0, len(raw) - frame_size + 1, frame_size)]


def _frame_comparison(old_video: Path, new_video: Path, duration: float) -> dict:
    import cv2

    old_frames = _decode_gray(old_video)
    new_frames = _decode_gray(new_video)
    count = min(len(old_frames), len(new_frames), int(round(duration * 2)))
    rows = []
    for index in range(count):
        old_frame, new_frame = old_frames[index], new_frames[index]
        old_blur = cv2.GaussianBlur(old_frame, (0, 0), 4.0)
        new_blur = cv2.GaussianBlur(new_frame, (0, 0), 4.0)
        old_residual = np.abs(old_frame.astype(np.int16) - old_blur.astype(np.int16))
        new_residual = np.abs(new_frame.astype(np.int16) - new_blur.astype(np.int16))
        rows.append({"time": round(index / 2.0, 3),
                     "mean_abs_difference": round(float(np.mean(np.abs(old_frame.astype(np.int16) - new_frame.astype(np.int16)))), 4),
                     "old_evidence_fraction": round(float(np.mean(old_residual >= 8)), 6),
                     "new_evidence_fraction": round(float(np.mean(new_residual >= 8)), 6),
                     "old_laplacian_variance": round(float(cv2.Laplacian(old_frame, cv2.CV_32F).var()), 4),
                     "new_laplacian_variance": round(float(cv2.Laplacian(new_frame, cv2.CV_32F).var()), 4)})
    problem_ranges = [(2.0, 5.0), (7.0, 11.0), (14.0, 19.0)]
    affected = [row for row in rows if any(a <= row["time"] < b for a, b in problem_ranges)]
    return {"version": "stage6c3-old-new-pixel-comparison-1", "sample_fps": 2, "frame_count": len(rows),
            "same_timestamp_contract": True, "timestamps_seconds": [row["time"] for row in rows],
            "problem_ranges_seconds": problem_ranges, "problem_range_samples": affected,
            "old_sha256": cinematic._sha256(old_video), "new_sha256": cinematic._sha256(new_video),
            "frames": rows,
            "note": "Both MP4s were decoded at the same timestamps and resolution; this is mechanical pixel evidence, not visual acceptance."}


def _comparative_contact_sheet(old_video: Path, new_video: Path, destination: Path, duration: float) -> dict:
    from PIL import Image, ImageDraw

    timestamps = [round(x, 3) for x in np.linspace(0.0, max(0.0, duration - 0.05), 16)]
    tile_w, tile_h = 180, 320
    columns, rows = 8, 2
    sheet = Image.new("RGB", (columns * tile_w, rows * tile_h * len(timestamps) // columns + tile_h), "#101010")
    draw = ImageDraw.Draw(sheet)
    with tempfile.TemporaryDirectory(prefix="stage6c3-contact-", dir=config.TMP_DIR) as tmp:
        tmp_path = Path(tmp)
        for index, timestamp in enumerate(timestamps):
            for side, video in enumerate((old_video, new_video)):
                frame = tmp_path / f"{index}-{side}.jpg"
                subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{timestamp:.3f}", "-i", str(video),
                                "-frames:v", "1", "-vf", f"scale={tile_w}:{tile_h}:flags=lanczos", "-q:v", "3", str(frame)],
                               check=True)
                image = Image.open(frame).convert("RGB")
                slot = index * 2 + side
                x = (slot % columns) * tile_w
                y = (slot // columns) * tile_h
                sheet.paste(image, (x, y))
                draw.rectangle((x + 2, y + 2, x + 110, y + 20), fill="#000000")
                draw.text((x + 5, y + 5), f"{timestamp:.1f}s {'OLD' if side == 0 else 'NEW'}", fill="#ffffff")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, quality=88, optimize=True)
    return {"status": "MEASURED", "file": destination.name, "timestamps": timestamps,
            "layout": "same timestamp pairs: OLD then NEW", "tile": [tile_w, tile_h]}


def main() -> int:
    old_video = OLD / "result.mp4"
    source = BASELINE / "source.mkv"
    if not OLD.is_dir() or not old_video.is_file() or not source.is_file():
        raise SystemExit(f"Saved Stage 6C.2 artifact or source unavailable: old={OLD} source={source}")
    if cinematic._sha256(old_video) != OLD_SHA256:
        raise SystemExit("Refusing replay: the saved Stage 6C.2 MP4 SHA-256 changed")
    if OUT.exists():
        raise SystemExit(f"Refusing to overwrite existing Stage 6C.3 artifact: {OUT}")
    OUT.mkdir(parents=True)
    plan = cinematic._json_read(OLD / "edit-plan.json", {})
    if not plan or len(plan.get("segments") or []) != 13:
        raise SystemExit("Saved Stage 6C.2 edit plan is missing or changed")
    options = _options()
    track = cinematic._library_track(TRACK_ID)
    music_path = cinematic._track_path(track)
    if cinematic._sha256(music_path) != track.get("sha256"):
        raise SystemExit("Selected music bytes do not match the saved library fingerprint")

    # Copy immutable inputs and prior reports for a complete audit trail.  The
    # renderer will replace only its own output diagnostics in this sibling.
    for name in ("edit-plan.json", "captions.ass", "captions.srt", "captions-timeline.json", "words.json",
                 "dialogue-search.json", "transcript.json", "music-analysis.json", "license.json",
                 "scene-analysis.json", "event-analysis.json", "ai-scene-selection.json", "director-report.json",
                 "global-discovery.json", "selection-audit.json", "target-material-blocker.json"):
        if (OLD / name).is_file():
            shutil.copy2(OLD / name, OUT / name)
    write(OUT / "stage6c3-regression.json", {
        "version": "stage6c3-adaptive-foreground-regression-1", "baseline_job": OLD.name,
        "source": source.name, "saved_plan_reused": True, "global_discovery_reused": True,
        "director_reused": True, "mixer_options_reused": True, "paid_ai_calls": 0,
        "music_track_id": TRACK_ID, "music_sha256": track.get("sha256"),
        "old_result_sha256": OLD_SHA256, "source_intervals_reused": True,
        "captions_reused": True, "speech_reused": True,
        "note": "Only adaptive foreground rendering and its mechanical diagnostics changed in this replay."})

    render = cinematic.render_plan(source, music_path, plan, options, OUT / "result.mp4", captions_ass=OUT / "captions.ass")
    write(OUT / "render-metrics.json", render)
    crop_rows = render.get("crop_diagnostics") or []
    coverage = cinematic.character_coverage_report(plan, crop_rows)
    coverage["target_character"] = options["target_character"]
    write(OUT / "character-coverage.json", coverage)
    write(OUT / "crop-trajectory.json", {"version": "cinematic-crop-trajectory-6c3", "segments": crop_rows,
                                          "mode_seconds": coverage["composition_modes_seconds"],
                                          "vertical_composition_share": coverage["vertical_composition_share"],
                                          "adaptive_foreground_is_not_full_vertical": True})

    audio_metrics = cinematic._json_read(OUT / "audio-metrics.json", {})
    balance = audio_metrics.get("speech_music_balance") or {}
    write(OUT / "speech-music-balance.json", {"version": "cinematic-speech-music-balance-6c3", "audio_mode": options["audio_mode"],
                                               "music_track_id": TRACK_ID, "music_sha256": track.get("sha256"),
                                               "speech_music_balance": balance, "final_mix": audio_metrics.get("final_mix"),
                                               "final_mix_windows": audio_metrics.get("final_mix_windows"),
                                               "speech_component_windows": audio_metrics.get("speech_component_windows"),
                                               "music_component_windows": audio_metrics.get("music_component_windows"),
                                               "gain_settings": audio_metrics.get("gain_settings"),
                                               "human_listening_acceptance": "BLOCKED_HUMAN_LISTENING_REQUIRED",
                                               "note": "Decoded balance, loudness and true peak are mechanical evidence; intelligibility and artistic acceptance remain separate gates."})
    write(OUT / "captions-timeline-report.json", {"version": "cinematic-captions-timeline-report-6c3",
                                                   "timeline": cinematic._json_read(OUT / "captions-timeline.json", {}),
                                                   "caption_frame_comparison": cinematic._json_read(OUT / "caption-pixel-comparison.json", {}),
                                                   "audio_link": "captions use the retained dialogue windows from the saved plan"})

    foreground_pixels = cinematic._json_read(OUT / "foreground-pixel-verification.json", {})
    write(OUT / "pixel-verification-report.json", {"version": "stage6c3-pixel-verification-report-1",
                                                   "foreground": foreground_pixels,
                                                   "old_new": _frame_comparison(old_video, OUT / "result.mp4", 30.0),
                                                   "status": foreground_pixels.get("status", "NOT_AVAILABLE")})
    contact = _comparative_contact_sheet(old_video, OUT / "result.mp4", OUT / "comparative-contact-sheet.jpg", 30.0)
    write(OUT / "comparative-contact-sheet.json", contact)

    decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(OUT / "result.mp4"), "-f", "null", "-"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    probe = cinematic._probe(OUT / "result.mp4")
    gate = cinematic.quality_gate(plan, OUT / "result.mp4", OUT / "captions-timeline.json", OUT / "captions.ass")
    gate["checks"]["same_saved_source_intervals"] = True
    gate["checks"]["old_mp4_hash_preserved"] = cinematic._sha256(old_video) == OLD_SHA256
    gate["checks"]["no_paid_ai_calls"] = True
    gate["checks"]["full_decode"] = decoded.returncode == 0
    gate["technical_errors"] = [key for key, value in gate["checks"].items() if not value]
    gate["errors"] = gate["technical_errors"]
    gate["technical_status"] = "PASS" if not gate["technical_errors"] else "FAIL"
    gate["artistic_acceptance"] = "NOT_RUN_INDEPENDENT_REVIEW"
    gate["listening_acceptance"] = "BLOCKED_HUMAN_LISTENING_REQUIRED"
    write(OUT / "quality-gate.json", gate)
    write(OUT / "artifact-hash.json", {"file": "result.mp4", "sha256": cinematic._sha256(OUT / "result.mp4"),
                                        "bytes": (OUT / "result.mp4").stat().st_size})
    write(OUT / "final-decode.json", {"status": "PASS" if decoded.returncode == 0 else "FAIL", "probe": probe,
                                      "stderr": decoded.stderr[-1000:]})
    write(OUT / "stage6c3-comparison.json", {"baseline_job": OLD.name, "stage6c3_job": OUT.name,
                                              "old_mp4_sha256": OLD_SHA256, "new_mp4_sha256": cinematic._sha256(OUT / "result.mp4"),
                                              "same_timestamps": True, "duration_seconds": plan.get("total_duration"),
                                              "selected_shots": len(plan.get("segments") or []),
                                              "episode_duration_seconds": _episode_seconds(plan),
                                              "target_presence_share": coverage["target_presence_share"],
                                              "vertical_composition_share": coverage["vertical_composition_share"],
                                              "speech_music_balance_db": balance.get("active_speech_minus_music_db"),
                                              "loudness": (audio_metrics.get("final_mix") or {}).get("loudness"),
                                              "foreground_pixel_status": foreground_pixels.get("status"),
                                              "quality_gate": gate["technical_status"]})
    print(json.dumps({"artifact": str(OUT), "result": str(OUT / "result.mp4"),
                      "old_sha256": OLD_SHA256, "new_sha256": cinematic._sha256(OUT / "result.mp4"),
                      "status": gate["technical_status"], "foreground_pixels": foreground_pixels.get("status"),
                      "coverage": coverage, "quality_gate_errors": gate["technical_errors"]}, ensure_ascii=False, indent=2))
    return 0 if decoded.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
