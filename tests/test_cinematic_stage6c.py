"""Stage 6C pure contracts: dialogue, audio track choice, director order and tracking."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from studio import cinematic, cinematic_stage6c as c  # noqa: E402


fails = []


def check(label, condition):
    if condition:
        print("PASS", label)
    else:
        print("FAIL", label)
        fails.append(label)


try:
    stage_options = cinematic.normalize_options({"audio_mode": "dialogue_music", "audio_track_index": 1,
                                                   "audio_language": "ru", "speech_volume_db": 0,
                                                   "music_volume_db": -15})
    check("Stage 6C options expose explicit track and voice-priority controls",
          stage_options["audio_mode"] == "dialogue_music" and stage_options["audio_track_index"] == 1 and
          stage_options["audio_language"] == "ru" and stage_options["speech_volume_db"] == 0 and
          stage_options["music_volume_db"] == -15)
except Exception:
    check("Stage 6C options expose explicit track and voice-priority controls", False)


streams = [{"audio_ordinal": 0, "index": 1, "language": "rus", "title": "DUB"},
           {"audio_ordinal": 1, "index": 2, "language": "eng", "title": "Original"}]
check("explicit audio track wins over language", c.select_audio_stream(streams, 1, "ru")["title"] == "Original")
check("language selects the Russian audio stream", c.select_audio_stream(streams, -1, "ru")["audio_ordinal"] == 0)

words = [{"w": "Гай", "s": 0.10, "e": 0.35}, {"w": "говорит", "s": 0.36, "e": 0.70},
         {"w": "правду.", "s": 0.72, "e": 1.10}, {"w": "Потом", "s": 1.80, "e": 2.10},
         {"w": "уходит", "s": 2.12, "e": 2.50}]
phrases = c.merge_dialogue_phrases(words)
check("dialogue is grouped into completed phrases", len(phrases) == 2 and phrases[0]["text"].endswith("правду."))
profile = c.ducking_profile(phrases, 4.0)
check("ducking profile carries bounded attack release and speech windows", profile["attack_ms"] == 35 and profile["release_ms"] == 450 and len(profile["windows"]) == 2)

cross_shot_words = [{"w": "Это", "s": 0.10, "e": 0.28, "source_segment": "s1", "source_s": 10.10, "source_e": 10.28},
                    {"w": "законченная", "s": 0.30, "e": 0.64, "source_segment": "s2", "source_s": 10.30, "source_e": 10.64},
                    {"w": "реплика.", "s": 0.66, "e": 0.92, "source_segment": "s2", "source_s": 10.66, "source_e": 10.92}]
cross_shot = cinematic._dialogue_timeline(cross_shot_words, {"total_duration": 1.0}, {"audio_mode": "dialogue_music"})
check("dialogue phrase survives an approved shot boundary", len(cross_shot["phrases"]) == 1 and
      cross_shot["phrases"][0]["text"] == "Это законченная реплика." and
      cross_shot["phrases"][0]["source_segments"] == ["s1", "s2"] and len(cross_shot["windows"]) == 2)
discontinuous = [{"w": "Первая", "s": 0.10, "e": 0.30, "source_segment": "s1", "source_s": 10.10, "source_e": 10.30},
                 {"w": "фраза.", "s": 0.35, "e": 0.60, "source_segment": "s1", "source_s": 10.35, "source_e": 10.60},
                 {"w": "Вторая", "s": 0.65, "e": 0.85, "source_segment": "s2", "source_s": 12.00, "source_e": 12.20},
                 {"w": "фраза.", "s": 0.90, "e": 1.00, "source_segment": "s2", "source_s": 12.25, "source_e": 12.35}]
split_dialogue = cinematic._dialogue_timeline(discontinuous, {"total_duration": 1.0}, {"audio_mode": "dialogue_music"})
check("discontinuous source moments do not become one phrase", len(split_dialogue["phrases"]) == 2)
boundary_plan = {"segments": [{"source_id": "s1", "source_in": 10.0, "source_out": 11.0, "timeline_in": 0.0,
                                "timeline_out": 1.0, "playback_speed": 1.0, "transition": {"duration": 0}},
                               {"source_id": "s2", "source_in": 11.0, "source_out": 12.0, "timeline_in": 1.0,
                                "timeline_out": 2.0, "playback_speed": 1.0, "transition": {"duration": 0}}]}
crossing_word = cinematic.remap_caption_words([{"w": "код", "s": 10.90, "e": 11.10}], boundary_plan)
check("caption mapper keeps a word crossing contiguous approved shots", len(crossing_word) == 1 and
      crossing_word[0]["s"] == 0.9 and crossing_word[0]["e"] == 1.1 and
      crossing_word[0]["source_segments"] == ["s1", "s2"])

approved = [{"id": "s1", "event_id": "e1"}, {"id": "s2", "event_id": "e1"},
            {"id": "s3", "event_id": "e2"}, {"id": "s4", "event_id": "e3"}]
ordered = c.director_shot_order(approved, ["s4", "s1", "unknown"], ["s3", "s2"])
check("director order uses only approved IDs and applies the requested order", [x["id"] for x in ordered][:2] == ["s4", "s1"] and all(x["id"] != "unknown" for x in ordered))

frames = [{"time": 0.0, "detections": [{"x": .10, "y": .10, "w": .20, "h": .30, "confidence": .9, "appearance": [1, 0]}]},
          {"time": 0.5, "detections": [{"x": .11, "y": .11, "w": .20, "h": .30, "confidence": .88, "appearance": [.99, .01]}]},
          {"time": 1.0, "detections": [{"x": .70, "y": .10, "w": .20, "h": .30, "confidence": .9, "appearance": [0, 1]}]}]
tracks = c.assign_subject_tracks(frames)
check("temporal tracking distinguishes a new subject", len(tracks) == 2 and tracks[0]["observation_count"] == 2)

if fails:
    raise SystemExit("\n".join(fails))
print("ALL PASSED")
