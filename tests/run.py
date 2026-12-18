"""Run the test suite against a throwaway copy of the app.

    python tests/run.py

Starts PeakCut on a spare port with an empty, temporary data folder, runs the tests against it, then stops it and
deletes the folder. Your real data and your running server are never touched. No AI key is needed: the tests cover accounts, permissions, limits and the queue, not clip quality."""
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("PEAKCUT_TEST_PORT", "8799"))
BASE = f"http://127.0.0.1:{PORT}"


def main() -> int:
    data = Path(tempfile.mkdtemp(prefix="peakcut-test-"))
    no_proxy = ",".join(x for x in (os.environ.get("NO_PROXY", ""), "127.0.0.1", "localhost") if x)
    env = {**os.environ, "NO_PROXY": no_proxy, "PEAKCUT_DATA": str(data), "PEAKCUT_PORT": str(PORT), "PEAKCUT_PUBLIC_URL": BASE,
           "PEAKCUT_HOST": "127.0.0.1", "PEAKCUT_AUTO_RELOAD": "0", "DATABASE_URL": "",
           "PYTHONPATH": os.pathsep.join(x for x in (str(ROOT), os.environ.get("PYTHONPATH", "")) if x),
           "PEAKCUT_ACCOUNTS": "1", "PEAKCUT_FETCH_MODEL": "0", "PEAKCUT_UPDATE_CHECK": "0",                   # these tests are about people signing in; tests/test_local.py covers the default
           # nothing outside this machine is contacted: no AI, no email, no Google sign-in
           "PEAKCUT_SMTP_HOST": "", "PEAKCUT_VERIFY_EMAIL": "1",   # the tests cover the confirm-your-email rule
           "GOOGLE_CLIENT_ID": "", "GOOGLE_CLIENT_SECRET": "", "GOOGLE_CLIENT_FILE": "", "PYTHONUNBUFFERED": "1",
           "PEAKCUT_AI_KEY": "", "PEAKCUT_AI_KEY_FILE": "", "PEAKCUT_AI_MODELS": "",
           "PEAKCUT_UPLOAD_PART_MB": "5", "PEAKCUT_MAX_UPLOAD_MB": "64"}
    log = data / "server.log"
    failed = []
    with log.open("w", encoding="utf-8") as out:
        # a stand-in AI: videos are only accepted with one set up, and nothing listens at this address
        stand_in = {"PEAKCUT_AI_PROVIDER": "ollama", "PEAKCUT_AI_MODELS": "test-model", "PEAKCUT_AI_BASE_URL": "http://127.0.0.1:9/v1"}
        server = subprocess.Popen([sys.executable, "-m", "studio.server"], cwd=ROOT, env={**env, **stand_in}, stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(90):
            try:
                urllib.request.urlopen(BASE + "/healthz", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if server.poll() is not None:
                    print(log.read_text(encoding="utf-8", errors="replace")[-2000:])
                    return 1
                time.sleep(1)
        else:
            print("The test server did not start.")
            return 1
        runs = [("permissions", ["tests/test_permissions.py", BASE, str(ROOT), sys.executable]),
                ("cinematic edit engine: media, music, plan and decode", ["tests/test_cinematic.py"]),
                ("Adaptive Music Intelligence V1.1: discovery, render manifest and local replacement", ["tests/test_adaptive_music_intelligence.py", "tests/test_adaptive_music_v11.py"]),
                ("cinematic single Russian Story product profile", ["tests/test_cinematic_story_product.py"]),
                ("audience discovery editorial ranking", ["tests/test_audience_discovery.py"]),
                ("Editorial Intelligence V1: hook, pacing and payoff", ["tests/test_editorial_intelligence.py"]),
                ("Executable Editorial Direction V2.1", ["tests/test_editorial_direction_v21.py", "tests/test_editorial_direction_v21_integration.py"]),
                ("Bounded autonomous Editorial Director V2.2", ["tests/test_editorial_direction_v22.py", "tests/test_editorial_direction_v22_integration.py"]),
                ("profile-aware Story music finishing and unified captions", ["tests/test_editing_profile.py", "tests/test_editing_profile_integration.py", "tests/test_signature_captions.py", "tests/test_profile_editing_v2.py", "tests/test_signature_captions_v21.py", "tests/test_signature_captions_v21_render.py", "tests/test_signature_captions_v3.py"]),
                ("Signature V4 clustered chipped ink and native render", ["tests/test_chipped_ink.py", "tests/test_signature_captions_v4.py"]),
                ("Codex Native Production direct EDL and media contracts", ["tests/test_codex_production.py", "tests/test_codex_production_media.py", "tests/test_speech_quality.py", "tests/test_independent_asr.py", "tests/test_speech_reference.py", "tests/test_direct_reframe.py", "tests/test_direct_finishing.py", "tests/test_direct_rhythm.py", "tests/test_direct_face_evidence.py", "tests/test_direct_subject_association.py", "tests/test_editor_preview.py"]),
                ("Codex Video Editor app-server adapter contracts", ["tests/test_codex_editor.py"]),
                ("cinematic render resilience and audio-only rebalance", ["tests/test_cinematic_render_resilience.py"]),
                ("source-bound story ranking and batch selection", ["tests/test_story_ranking.py", "tests/test_viral_scene_intelligence.py", "tests/test_whole_story_intelligence.py"]),
                ("Semantic Movie Understanding V1 and Narrative Discovery V3", ["tests/test_semantic_movie_understanding.py", "tests/test_narrative_discovery.py"]),
                ("Story Arc Intelligence V1: graph, source evidence, links, review and production adapter", ["tests/test_story_arc_intelligence.py", "tests/test_movie_story_graph.py", "tests/test_story_arc_review.py", "tests/test_story_arc_integration.py", "tests/test_story_arc_retrieval.py", "tests/test_story_first_discovery_transport.py", "tests/test_story_arc_expansion.py", "tests/test_story_arc_whole_selection.py"]),
                ("cinematic strict vertical active-speaker contract", ["tests/test_cinematic_active_speaker.py"]),
                ("cinematic Stage 6B: director modes, pacing and caption remap", ["tests/test_cinematic_stage6b.py"]),
                ("cinematic Stage 6B.4: duration capacity, timeline contract and fail-closed gate", ["tests/test_cinematic_duration.py"]),
                ("cinematic Stage 6B.5: crop, speech and stream contracts", ["tests/test_cinematic_contract.py"]),
                ("subject-aware Story crop policy", ["tests/test_subject_framing_v2.py", "tests/test_editorial_execution_audit_v2.py", "tests/test_subject_framing_integration_v2.py"]),
                ("cinematic Stage 6C.3: adaptive foreground pixel regression", ["tests/test_cinematic_foreground.py"]),
                ("cinematic Stage 6C: director, dialogue and subject contracts", ["tests/test_cinematic_stage6c.py"]),
                ("cinematic Stage 6C: retained audio and artifact integration", ["tests/test_cinematic_stage6c_integration.py"]),
                ("cinematic Stage 6C.4: strict vertical and final audio gates", ["tests/test_cinematic_stage6c4.py"]),
                ("cinematic Stage 6C.5: dialogue preservation and balanced ducking", ["tests/test_cinematic_stage6c5.py"]),
                ("cinematic Stage 6D: semantic blocks, solver and plan-only gate", ["tests/test_cinematic_stage6d.py"]),
                ("cinematic Stage 6D: persisted capacity fixture regression", ["tests/test_cinematic_stage6d_r42.py"]),
                ("cinematic Stage 6D: bounded search, stress and cancellation", ["tests/test_cinematic_stage6d_limits.py"]),
                ("cinematic jobs: cancellation and restart recovery", ["tests/test_cinematic_job_recovery.py"]),
                ("scene analysis performance, checkpoints and saved-job recovery", ["tests/test_scene_analysis_performance_recovery.py"]),
                ("cinematic Stage 6E.0/6E.3: speech states, provenance and narrative Director", ["tests/test_cinematic_stage6e.py"]),
                ("cinematic Stage 6F: finishing, crop policy, metadata and AAC peak", ["tests/test_cinematic_stage6f.py"]),
                ("reference visual editing: profiles, reserve, accents and frame clock", ["tests/test_visual_editing.py"]),
                ("reference visual V1.1: exposure, semantic accents, FFmpeg clock", ["tests/test_visual_finishing.py"]),
                ("V1.3 soundtrack dramaturgy, measured onset and frame clock", ["tests/test_music_payoff.py"]),
                ("cinematic Publishing Intelligence local drafts", ["tests/test_publishing_intelligence.py"]),
                ("cinematic Publishing Intelligence integration", ["tests/test_publishing_integration.py"]),
                ("cinematic Stage 6F.2: automatic Narrative Director and accounting", ["tests/test_cinematic_stage6f2.py"]),
                ("cinematic Stage 6F.4: production parity and Director wiring", ["tests/test_cinematic_stage6f4.py"]),
                ("cinematic Stage 6F: source audio preservation regressions", ["tests/test_cinematic_stage6f_audio.py"]),
                ("cinematic Stage 6E.1: canonical source speech index", ["tests/test_speech_index.py"]),
                ("cinematic Stage 6E.2: neural speech VAD and verified activity map", ["tests/test_speech_vad.py"]),
                ("cinematic Stage 6D: zero-budget AI ledger", ["tests/test_ai_budget.py"]),
                ("cinematic AI Director activation and multimodal budget", ["tests/test_cinematic_ai_activation.py"]),
                ("cinematic compact AI payloads and structured Director responses", ["tests/test_cinematic_ai_payload.py"]),
                ("cinematic AI failure recovery, cache reuse and mode routing", ["tests/test_cinematic_recovery.py"]),
                ("cinematic automatic dialogue-boundary recovery", ["tests/test_cinematic_dialogue_recovery.py"]),
                ("cinematic source storage: dry-run, hard links and deletion", ["tests/test_storage_dedup.py"]),
                ("cinematic Stage 6B.2: Russian locale and runtime UI provenance", ["tests/test_ui_i18n.py"]),
                ("abuse and limits", ["tests/test_abuse.py", BASE, str(ROOT)]),
                ("queue under load", ["tests/test_load_queue.py", str(ROOT)]),
                ("a day-long video in little memory", ["tests/test_longvideo.py"]),
                ("hook boxes fit and disappear before captions", ["tests/test_hook_layout.py"]),
                ("failed video stretches share one full-source fallback", ["tests/test_download_fallback.py"]),
                ("deleting and bulk actions", ["tests/test_delete.py"]),
                ("saving a video when Windows says busy", ["tests/test_jobsave.py"]),
                ("your own big text on the clips", ["tests/test_bigtext.py"]),
                ("hashtags made without an AI", ["tests/test_hashtags.py"]),
                ("big uploads in pieces", ["tests/test_upload_parts.py", BASE]),
                ("AI services", ["tests/test_ai.py"]),
                ("no sign-in, and the AI key from the dashboard", ["tests/test_local.py"]),
                ("Hindi and Urdu captions in Roman letters", ["tests/test_roman.py"]),
                ("turning captions off and back on", ["tests/test_captions.py"]),
                ("connecting YouTube, Instagram and TikTok", ["tests/test_connect.py"]),
                ("the new-version notice", ["tests/test_updates.py"]),
                ("no limits by default", ["tests/test_limits.py"]),
                ("captions never overlap, stuck clips, sentence endings", ["tests/test_stuck.py"]),
                ("ad breaks and frozen screens", ["tests/test_static.py"]),
                ("answers that are not quite right", ["tests/test_answer.py"]),
                ("waiting out AI rate limits", ["tests/test_retry.py"]),
                ("knowing which game a stream is", ["tests/test_games.py"]),
                ("finding the facecam in a gaming stream", ["tests/test_facecam.py"]),
                ("recording time: the buffer knows where each piece sits", ["tests/test_live_times.py"]),
                ("fresh installs: ffmpeg, the speech model, AI errors", ["tests/test_tools.py"]),
                ("the storage folder: full drive, open, move", ["tests/test_storage.py"]),
                ("security: visitor address, email addresses, Google sign-in, prompts", ["tests/test_hardening.py"]),
                ("long logs, the machine monitor, failed recordings, admin day totals", ["tests/test_robustness.py"]),
                ("speech models for other languages: Arabic, downloads, the second machine", ["tests/test_speech.py"]),
                ("post text: write again with AI, edit, post without re-making", ["tests/test_post_text.py"]),
                ("live recording stops and empty stream URLs", ["tests/test_live.py"]),
                ("deleting keeps what was not asked for; a stopped stream is skipped", ["tests/test_keep_on_delete.py"]),
                ("content schedule: by day, moved, posted now, owner only", ["tests/test_schedule.py"]),
                ("a campaign posts its clips by itself: score, gap, daily limit", ["tests/test_campaign_autopost.py"]),
                ("templates: ready-made and own, picked per video or streamer, old looks kept", ["tests/test_templates.py"]),
                ("Twitch ads are left out of recordings", ["tests/test_adskip.py"]),
                ("the Twitch relay keeps fMP4 playlists decodable", ["tests/test_adskip_fmp4_decode.py"]),
                ("a YouTube post is posted once YouTube has processed it", ["tests/test_youtube_processing.py"]),
                ("caption language: picked per video or streamer, translated line by line in sync", ["tests/test_caption_lang.py"]),
                ("a style without captions or heading: never asked of the AI", ["tests/test_style_parts.py"]),
                ("YouTube limits wait instead of failing; videos gone from YouTube stop showing as posted", ["tests/test_yt_limits.py"]),
                ("video quality follows the style", ["tests/test_quality.py"]),
                ("editorial quality evidence diagnostics", ["tests/test_editorial_quality_v1.py"]),
                ("scene-aware Smart Reframe V3 and native caption pixel integrity", ["tests/test_smart_reframe_v3.py", "tests/test_caption_pixel_integrity.py"]),
                ("the streamer's cam found by the AI on real frames, checked", ["tests/test_facecam_ai.py"]),
                ("admin account list, any size", ["tests/test_admin_users.py"]),
                ("feedback: seen on view, removable", ["tests/test_feedback.py"]),
                ("channel links and auto-record back-off", ["tests/test_channel_links.py"]),
                ("live always gives a clip, hand clips always titled", ["tests/test_live_floor.py"]),
                ("live now: find a streamer, clip 24/7", ["tests/test_discover.py"]),
                ("clip anyway when nothing was found", ["tests/test_clip_anyway.py"]),
                ("yt-dlp errors in plain words", ["tests/test_friendly_errors.py"]),
                ("live clips keep their footage while waiting", ["tests/test_live_buffer.py"]),
                ("the recorder service runs ffmpeg apart from the app", ["tests/test_recorder.py"]),
                ("a live recording carries on through an app restart", ["tests/test_recorder_restart.py"]),
                ("live recording without the recorder: drop, reconnect, end", ["tests/test_recorder_local.py"]),
                ("a restart carries the same recording on: clock, transcript, clips", ["tests/test_recorder_resume.py"]),
                ("campaign logo, tags and sentence titles", ["tests/test_campaign.py"]),
                ("campaigns to earn from, read from Content Rewards", ["tests/test_campaigns.py"]),
                ("each campaign's own result rules", ["tests/test_campaign_rules.py"]),
                ("YouTube keeps working when it refuses this server", ["tests/test_youtube_routes.py"]),
                ("cancelling a video while it is being made", ["tests/test_cancel.py"]),
                ("the speech machine starts fresh when its memory fills", ["tests/test_asr_worker.py"]),
                ("the AI hears each decided clip (Gemini only); chat speed on Kick too", ["tests/test_listen.py"]),
                ("live recording gets past the opening ad, and says when it is stuck", ["tests/test_live_recovery.py"]),
                ("updating from an older PeakCut: everything is still there", ["tests/test_upgrade.py"]),
                ("the app icon and the updated message", ["tests/test_app_icon.py"]),
                ("no working AI key, no clipping", ["tests/test_need_key.py"])]
        for name, args in runs:
            print(f"\n=== {name} ===", flush=True)
            # A Python script can execute one unittest file directly, but extra
            # test-file paths become unittest argv and are treated as module
            # names by the first script.  Run grouped test files through the
            # unittest loader instead.
            if len(args) > 1 and all(Path(arg).suffix == ".py" for arg in args):
                modules = [Path(arg).with_suffix("").as_posix().replace("/", ".") for arg in args]
                command = [sys.executable, "-m", "unittest", *modules]
            else:
                command = [sys.executable, *args]
            r = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
            lines = (r.stdout + r.stderr).splitlines()
            passed = sum(1 for x in lines if x.startswith("PASS"))
            for x in lines:
                if not x.startswith("PASS") and x.strip():
                    print("  " + x)
            print(f"  {passed} checks passed")
            if r.returncode != 0 or any(x.startswith("FAIL") for x in lines):
                failed.append(name)
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        shutil.rmtree(data, ignore_errors=True)
    print("\nFAILED: " + ", ".join(failed) if failed else "\nAll tests passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
