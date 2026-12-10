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
check("ducking profile carries balanced attack release and speech windows", profile["attack_ms"] == 80 and profile["release_ms"] == 350 and profile["music_drop_db"] == 6.0 and len(profile["windows"]) == 2)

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
cut_tracks = c.assign_subject_tracks([
    {"time": 0.0, "shot_id": "shot-a", "detections": [{"x": .20, "y": .10, "w": .20, "h": .30,
                                                            "confidence": .9, "appearance": [1, 0]}]},
    {"time": 0.5, "shot_id": "shot-b", "detections": [{"x": .20, "y": .10, "w": .20, "h": .30,
                                                            "confidence": .9, "appearance": [1, 0]}]},
])
check("shot change resets local tracking state", len(cut_tracks) == 2 and
      all(row["observation_count"] == 1 for row in cut_tracks))

cross_event = [
    {"id": "e1", "subject_tracks": [{"id": "subject-001", "observations": [
        {"time": 0.1, "shot_id": "s1", "box": {"x": .1, "y": .1, "w": .2, "h": .3}, "confidence": .9, "appearance": [1, 0, 0]},
    ]}]},
    {"id": "e2", "subject_tracks": [{"id": "subject-003", "observations": [
        {"time": 1.1, "shot_id": "s2", "box": {"x": .2, "y": .1, "w": .2, "h": .3}, "confidence": .88, "appearance": [.99, .01, 0]},
    ]}]},
    {"id": "e3", "subject_tracks": [{"id": "subject-004", "observations": [
        {"time": 2.1, "shot_id": "s3", "box": {"x": .3, "y": .1, "w": .2, "h": .3}, "confidence": .87, "appearance": [0, 1, 0]},
    ]}]},
]
reference = c.build_target_subject_reference(cross_event, ["s1", "s2", "s3"], "subject-001", "Guy")
check("target reference requires cross-event appearance agreement", reference is not None and reference["event_count"] == 2 and
      c.target_shot_evidence({"subject_track_ids": ["subject-001"], "subject_detections": [
          {"track_id": "subject-001", "appearance": [.99, .01, 0], "x": .1, "y": .1, "w": .2, "h": .3}
      ]}, "e1", reference)["status"] == "confirmed" and
      c.target_shot_evidence({"subject_track_ids": ["subject-004"]}, "e3", reference)["status"] == "not_present")
check("event-local track ID without visual evidence fails closed",
      c.target_shot_evidence({"subject_track_ids": ["subject-001"]}, "e1", reference)["status"] == "not_present")
matched, reason = c.match_reference_detections([{"x": .2, "y": .1, "w": .2, "h": .3, "confidence": .9,
                                                  "appearance": [.99, .01, 0]},
                                                 {"x": .7, "y": .1, "w": .2, "h": .3, "confidence": .9,
                                                  "appearance": [0, 1, 0]}], reference)
check("sampled detections fail closed to the named target", matched is not None and reason == "target reference matched")
cue_reference = {"appearance": [1, 0], "description": "A man in a blue shirt", "color_cues": {"blue_fraction": .2}}
cue_match, _ = c.match_reference_detections([{"appearance": [.99, .01], "color_cues": {"blue_fraction": .02}}], cue_reference)
check("visual clothing cue rejects a similarly lit but incompatible face", cue_match is None)
trajectory = c.smooth_subject_trajectory([
    {"time": 0.0, "box": {"x": .1, "y": .2, "w": .2, "h": .3}, "confidence": .9},
    {"time": .5, "box": {"x": .5, "y": .2, "w": .2, "h": .3}, "confidence": .9},
])
check("crop trajectory is smoothed and bounded", len(trajectory) == 2 and all("center_x" in x for x in trajectory) and
      abs(trajectory[1]["center_x"] - trajectory[0]["center_x"]) <= .12 + 1e-6)
check("smoothing preserves original detector boxes", trajectory[0]["box"]["x"] == .1 and
      trajectory[1]["box"]["x"] == .5)
check("containment sees real measured boxes, not invented smoothed boxes",
      not cinematic.cinematic_contract.trajectory_crop_safe(trajectory, 1920, 1080))
fitted_evidence = cinematic.cinematic_contract.fit_crop_trajectory(trajectory, 1920, 1080)
check("camera fitting restores containment without moving measurements",
      fitted_evidence is not None and fitted_evidence[1]["box"]["x"] == .5 and
      cinematic.cinematic_contract.trajectory_crop_safe(fitted_evidence, 1920, 1080))

multi_view = lambda value: {"x": .2, "y": .1, "w": .2, "h": .3, "confidence": .92,
                             "appearance": [1, 0, 0], "identity_descriptor": value,
                             "descriptor_version": "gray-gradient-1"}
global_events = [
    {"id": "e1", "start": 0, "end": 2, "shot_ids": ["g1"], "subject_tracks": [{"id": "subject-001", "observations": [
        {"time": 1, "shot_id": "g1", "box": multi_view([1, 0, 0, 0]), "confidence": .92,
         "appearance": [1, 0, 0], "identity_descriptor": [1, 0, 0, 0]}]}]},
    {"id": "e2", "start": 10, "end": 12, "shot_ids": ["g2"], "subject_tracks": [{"id": "subject-002", "observations": [
        {"time": 11, "shot_id": "g2", "box": multi_view([.98, .02, 0, 0]), "confidence": .91,
         "appearance": [1, 0, 0], "identity_descriptor": [.98, .02, 0, 0]}]}]},
    {"id": "e3", "start": 20, "end": 22, "shot_ids": ["g3"], "subject_tracks": []},
    {"id": "e4", "start": 30, "end": 32, "shot_ids": ["g4"], "subject_tracks": []},
]
global_scenes = [
    {"id": "g1", "start": 0, "end": 2, "duration": 2, "subject_track_ids": ["subject-001"], "subject_detections": [multi_view([1, 0, 0, 0])]},
    {"id": "g2", "start": 10, "end": 12, "duration": 2, "subject_track_ids": ["subject-002"], "subject_detections": [multi_view([.98, .02, 0, 0])]},
    {"id": "g3", "start": 20, "end": 22, "duration": 2, "subject_track_ids": [], "subject_detections": [multi_view([.97, .03, 0, 0])]},
    {"id": "g4", "start": 30, "end": 32, "duration": 2, "subject_track_ids": [], "subject_detections": [multi_view([0, 1, 0, 0])]},
]
global_reference = c.build_target_subject_reference(global_events[:2], ["g1", "g2"], "", "target", confirmed_by="user", allow_global=True)
global_report = c.discover_global_candidates(global_events, global_scenes, global_reference, source_duration=32)
check("global discovery promotes a new event only after multi-view identity agreement",
      global_reference["identity_scope"] == "global_multi_view" and "e3" in global_report["confirmed_event_ids"] and
      "g3" in global_report["candidate_shot_ids"] and global_report["rejection_reasons"].get("target reference not detected") == 1)
check("global discovery keeps an auditable full-index rejection row",
      global_report["searched_candidate_count"] == 4 and any(row["shot_id"] == "g4" and row["status"] != "confirmed"
                                                              for row in global_report["candidate_reasons"]))

if fails:
    raise SystemExit("\n".join(fails))
print("ALL PASSED")
