"""Stage 6B.2 UI locale persistence, fallback and runtime asset provenance."""
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["PEAKCUT_DATA"] = tempfile.mkdtemp(prefix="peakcut-ui-locale-")
os.environ["DATABASE_URL"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio import accounts, ctx, server  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
HTML = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
fails = []


def check(label, condition):
    print("PASS" if condition else "FAIL", label)
    if not condition:
        fails.append(label)


with ctx.as_user("u_local"):
    check("new local installs default to Russian", accounts.settings()["ui_locale"] == "ru")
    accounts.save_settings({"ui_locale": "en"})
    check("English locale persists to settings", accounts.settings()["ui_locale"] == "en")
    accounts._settings_mem.pop("u_local", None)
    check("English locale survives a fresh settings read", accounts.settings()["ui_locale"] == "en")
    accounts.save_settings({"ui_locale": "ru"})
    try:
        accounts.save_settings({"ui_locale": "de"})
    except ValueError:
        invalid_rejected = True
    else:
        invalid_rejected = False
    check("unsupported locale values are rejected", invalid_rejected)

required_controls = ["ce_video", "ce_track", "ce_duration", "ce_visual_preset", "ce_budget", "ce_editorial_v22",
                     "ce_batch_count", "ce_caption_preview", "ce_signature_status", "ce_caption_render_policy", "ce_lib_file"]
for control in required_controls:
    check(f"Cinematic control is present: {control}", f'id="{control}"' in HTML)
form = HTML.split("function drawCinematic(", 1)[1].split("function ceMessage(", 1)[0]
for removed in ("ce_edit_mode", "ce_planning_mode", "ce_focus", "ce_ai_mode", "ce_audio_mode",
                "ce_caption_mode", "ce_caption_language", "ce_hard_cut", "ce_genre", "ce_lib_genre",
                "ce_caption_style", "ce_caption_size", "ce_caption_position", "ce_caption_color",
                "ce_caption_highlight", "ce_style_cards"):
    check(f"obsolete control removed: {removed}", f'id="{removed}"' not in form)
check("only the explicit V2.2 experimental checkbox is present", form.count('type="checkbox"') == 1 and
      'id="ce_editorial_v22"' in form)
check("Story signature presets expose V4.3/V3.1 and preserve V2.1", "Signature V3.1 · Typography" in form and
      "Signature V4.3 · Chipped Ink" in form and 'value="peakcut-signature-v4"' in form and
      form.index('value="peakcut-signature-v4"') < form.index('value="peakcut-signature-v3.1"') and
      "Signature V2.1" in form and 'id="ce_caption_render_policy"' in form and
      'data-ce="signature-preview"' in form and 'data-ce="caption-style"' not in HTML)
payload = HTML.split("function ceFormOptions() {", 1)[1].split("async function cePreviewCaption()", 1)[0]
check("new Story payload defaults to V4.3", 'caption_render_policy: val("#ce_caption_render_policy") || "peakcut-signature-v4"' in payload)
for removed in ("caption_style", "caption_size", "caption_position", "caption_color", "caption_highlight_color"):
    check(f"obsolete Story payload key removed: {removed}", not re.search(r"\b" + removed + r"\s*:", payload))
check("Signature preview uses bundled fonts", 'url("/fonts/Oswald-Bold.ttf")' in HTML and
      'document.fonts.load' in HTML and '56.9792%' in HTML)
check("Signature preview has progressive reveal and reduced-motion behavior",
      "delay:i*400" in HTML and 'prefers-reduced-motion: reduce' in HTML)
check("V4.3 preview uses the native content-addressed RGBA layer",
      'id="ce_signature_layer"' in form and '/api/cinematic/signature-preview' in HTML and
      'cache:"no-store"' in HTML and 'preview.contract?.renderer' in HTML)
check("native Signature preview status uses the returned texture contract",
      "preview.contract.texture_coverage" in HTML and
      "preview.contract.texture_update_rate" in HTML and
      "покрытие 9% · 15 FPS" not in HTML and
      "9% coverage · 15 FPS" not in HTML)
check("legacy CSS V4 brightness simulation is removed",
      "ceGrunge" not in HTML and "linear-gradient(115deg,#f5f5f5" not in HTML)
font_response = server.caption_font("Montserrat-Black.ttf")
check("bundled Signature font is served by existing allowlisted route",
      Path(font_response.path).name == "Montserrat-Black.ttf" and Path(font_response.path).is_file()
      and font_response.media_type == "font/ttf")
v3_font_response = server.caption_font("Oswald-Bold.ttf")
check("bundled Signature V3.1 font is served by existing allowlisted route",
      Path(v3_font_response.path).name == "Oswald-Bold.ttf" and Path(v3_font_response.path).is_file()
      and v3_font_response.media_type == "font/ttf")
try:
    server.caption_font("unknown.ttf")
except Exception as exc:
    check("unknown font remains denied", getattr(exc, "status_code", None) == 404)
else:
    check("unknown font remains denied", False)

check("translation helper has an English fallback", "UI_LOCALE === \"ru\"" in HTML and "fallback = key" in HTML)
check("interface locale is separate from media language contracts", "ui_locale" in HTML and 'caption_language: "ru"' in HTML and "o_lang" in HTML)
check("single cinematic profile", 'edit_mode: "cinematic_story", planning_mode: "stage6c5"' in HTML and
      ('ai_mode: "enabled"' in HTML or 'ai_mode: Number.isFinite(budget)' in HTML) and
      ('music_source: musicSource' in HTML or 'music_source: "library"' in HTML))
check("Cinematic Story UI uses adaptive duration", 'id="ce_duration" disabled' in HTML and "Автоматически (30–60 сек.)" in HTML and
      'duration_mode: "adaptive", duration: 0' in HTML)
check("Cinematic Story UI defaults to balanced music gain", 'music_volume_db: -5.5, ducking_depth_db: 6' in HTML)
check("Russian dialogue and subtitles fixed", 'audio_mode: "dialogue_music", audio_language: "ru"' in HTML and
      'caption_mode: "all_dialogue", caption_language: "ru"' in HTML)
check("AI payment consent is explicit", "opts.director_budget_permission=true" in HTML and "await ask(" in HTML)
check("V2.2 is opt-in and serialized in the Story payload",
      'id="ce_editorial_v22"' in form and "editorial_direction_v22_enabled: !!document.querySelector" in payload)
check("AI recovery UI promises the local no-call rebuild", "cinematic.reason_ai_director" in HTML and
      "cinematic.local_plan_note" in HTML)

check("cinematic polling reconciles keyed jobs", 'CinematicUI.reconcileJobs($("#ce_jobs")' in HTML and
      'data-job-id="${esc(j.id)}"' in HTML and 'ceJobsRefreshPending' in HTML)
check("cinematic initial load shares the polling request gate",
      'Promise.all([api("/api/music"),fetchCinematicJobs()])' in HTML and
      'ceJobsRefreshPending = null' in HTML and 'fetchCinematicJobs();' in HTML)
check("terminal jobs omit live analysis ETA", 'const analysisLine = running && analysis.phase' in HTML)
check("cancelled budget confirmation does not patch the ledger", 'if (amount > 0 && !permission) return;' in HTML)
check("library selection changes music mode", 'if (a === "select-track") { $("#ce_music_mode").value="library"' in HTML)
check("rendered file is distinguished from publication approval", "MP4 ready for review" in HTML and
      "Artistic / listening acceptance" in HTML and "not approved" in HTML)
check("local recovery controls disclose local-only scope", "Rebuild edit (local only)" in HTML and "Resume batch (local only)" in HTML)
check("paid Discovery retry is explicit and single-job scoped",
      'retry-discovery' in HTML and 'paid-retry' in HTML and
      'request_digest: preview.request_digest' in HTML and 'siblings will not run' in HTML)
response = server._page("index.html")
digest = hashlib.sha256((ROOT / "web" / "index.html").read_bytes()).hexdigest()
check("runtime page points at the repository web directory", server.WEB.resolve() == (ROOT / "web").resolve())
check("runtime page exposes exact UI SHA", response.headers.get("x-peakcut-ui-sha256") == digest)
check("runtime app page is not stored in browser caches", response.headers.get("cache-control") == "private, no-store")

# The dictionary alone is not coverage evidence: every literal key used by the
# app must exist, and the Russian path must not silently render its English
# fallback for the normal user-facing controls.
ru_start = HTML.index("const RU = {")
ru_end = HTML.index("};", ru_start) + 2
assign_start = HTML.index("Object.assign(RU, {", ru_end)
assign_end = HTML.index("});", assign_start) + 3
dictionary_text = HTML[ru_start:ru_end] + HTML[assign_start:assign_end]
translation_keys = set(re.findall(r'"([^"\\]+)"\s*:', dictionary_text))
literal_calls = re.findall(r'\btr\(\s*"([^"\\]+)"', HTML)
missing_keys = sorted(set(literal_calls) - translation_keys)
check("all literal tr() keys exist in the Russian dictionary", not missing_keys)
if missing_keys:
    print("  missing:", ", ".join(missing_keys))

required_sections = {
    "home": ["home.hero_title", "nav.home"],
    "library": ["nav.videos", "library.no_videos"],
    "upload": ["add.make_clips", "add.video_link"],
    "live": ["live.find_streamers", "live.start_clipping"],
    "campaigns": ["nav.campaigns", "campaign.setup_title"],
    "schedule": ["nav.schedule", "schedule.add_to_schedule"],
    "styles": ["nav.styles", "styles.new_style"],
    "ai": ["nav.ai", "ai.get_key"],
    "cinematic": ["nav.cinematic", "cinematic.create"],
    "settings": ["nav.settings", "settings.language"],
    "auth": ["Create your account", "Sign in to PeakCut"],
}
for section, keys in required_sections.items():
    if section == "auth":
        auth_text = (ROOT / "web" / "auth.html").read_text(encoding="utf-8")
        check("authentication screen has RU/EN locale helper", 'localStorage.getItem("peakcut_ui_locale")' in auth_text and 'const tr = (en, ru)' in auth_text)
        continue
    check(f"{section} has translated section keys", all(k in translation_keys for k in keys))

fallback_allowlist = {
    "common.seconds", "common.video", "common.open", "common.cancel",
    # Provider/platform names and the Content ID product label are intentionally
    # preserved; they are not interface-language prose.
    "campaign.content_rewards", "cinematic.aura_phonk", "cinematic.content_id",
    "cinematic.phonk_value", "cinematic.placeholder_platforms",
}
same_fallbacks = []
for key, fallback in re.findall(r'\btr\(\s*"([^"\\]+)"\s*,\s*"([^"\\]*)"', HTML):
    if key in translation_keys and not any("\u0400" <= ch <= "\u04ff" for ch in fallback):
        # Extract the last declared value for this key; duplicate declarations
        # are allowed for compatibility with the Stage 6B.2 dictionary merge.
        values = re.findall(r'"' + re.escape(key) + r'"\s*:\s*"([^"]*)"', dictionary_text)
        if values and values[-1] == fallback and key not in fallback_allowlist:
            same_fallbacks.append(key)
check("Russian UI calls do not use English fallbacks", not same_fallbacks)
if same_fallbacks:
    print("  English fallbacks:", ", ".join(sorted(set(same_fallbacks))))
check("Russian plural helper covers 1/2-4/11-14 forms", "function ruPlural" in HTML and "x >= 11 && x <= 14" in HTML and "y >= 2 && y <= 4" in HTML)

for asset in ("auth.html", "reset.html", "admin.html"):
    asset_text = (ROOT / "web" / asset).read_text(encoding="utf-8")
    check(f"{asset} keeps the selected interface locale", 'localStorage.getItem("peakcut_ui_locale")' in asset_text)

print("ALL PASSED" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
