"""Short local media smoke; no speech model or provider calls."""
import array
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tools import codex_production as tool


class CodexNativeArtifactTests(unittest.TestCase):
    def test_render_refuses_no_music_before_creating_revision(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            clip={"id":"clip-01","music":None}
            edl={"clips":[clip]}
            admission={"clips":[{"duration":32.0}]}
            args=SimpleNamespace(clip=None,revision=0,edl="fixture",allow_no_music=False)
            with patch.object(tool,"load_workspace",return_value=(root,{})), \
                 patch.object(tool,"words_for",return_value=[]), \
                 patch.object(tool,"read",return_value=edl), \
                 patch.object(tool,"admit",return_value=admission), \
                 patch.object(tool,"make_base") as encode:
                with self.assertRaisesRegex(ValueError,"music_required_explicit_user_opt_out"):
                    tool.render(args)
                encode.assert_not_called()
            self.assertFalse((root/"renders").exists())

    def test_pixabay_observed_status_is_not_registered_or_unknown(self):
        track={"id":"pixabay-example","sha256":"a"*64,"license":{
            "status":"confirmed","confirmed_by_user":True,
            "source_url":"https://pixabay.com/music/example-123/",
            "content_id":"not_registered_observed","automatic_selection_allowed":True}}
        self.assertTrue(tool.approved_music(track))
        for status in ("registered","claimed","blocked","unknown","known"):
            with self.subTest(status=status):
                row={**track,"license":{**track["license"],"content_id":status}}
                self.assertIn("content_id_not_eligible",tool.music_exclusion_reasons(row))
        for key,value in (("confirmed_by_user",False),("automatic_selection_allowed",False)):
            row={**track,"license":{**track["license"],key:value}}
            self.assertFalse(tool.approved_music(row))
        self.assertFalse(tool.approved_music({**track,"sha256":""}))

    def test_caption_proof_rejects_stale_base_before_decode(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            folder=tool.revision_path(root,"clip-01",2)
            folder.mkdir(parents=True)
            base=folder/"base.mp4";base.write_bytes(b"base")
            result=folder/"result.mp4";result.write_bytes(b"result")
            tool.write(folder/"technical.json",{"source_sha256":"source","base_sha256":"stale",
                       "output_sha256":tool.sha(result)})
            args=SimpleNamespace(clip="clip-01",revision=2)
            with patch.object(tool,"load_workspace",return_value=(root,{"source_sha256":"source"})):
                with self.assertRaisesRegex(ValueError,"caption_proof_media_binding"):
                    tool.caption_proof(args)

    def test_framing_preview_samples_both_sides_of_internal_cut_and_caption_end(self):
        clip={"shots":[{"start_frame":300,"end_frame":480},
                       {"start_frame":600,"end_frame":720}]}
        first,second=tool.framing_samples(clip,[12.0,21.0],[{"end":1.5},{"end":7.5}])
        self.assertTrue({0,44,57,60,63,90,120,179}.issubset(first))
        self.assertTrue({0,27,30,33,44,60,119}.issubset(second))
        self.assertEqual(len(first),len(set(first)))

    def test_framing_preview_rejects_missing_or_changed_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            key="a"*64
            with self.assertRaisesRegex(ValueError,"framing_preview_required"):
                tool.verify_framing_preview(root,key)
            target=root/"framing-previews"/key
            target.mkdir(parents=True)
            page=target/"page-000.jpg"
            page.write_bytes(b"fixture")
            tool.write(target/"preview.json",{"key":key,"status":"GENERATED",
                       "pages":[{"file":page.name,"sha256":tool.sha(page)}]})
            self.assertEqual(tool.verify_framing_preview(root,key)["status"],"GENERATED")
            page.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"framing_preview_hash_mismatch"):
                tool.verify_framing_preview(root,key)

    def test_catalog_coverage_requires_source_bound_complete_pages(self):
        from studio import codex_production as c
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/"catalog").mkdir()
            m={"duration":60.0}
            words=[{"word_id":"w","w":"text","s":1.0,"e":1.2}]
            page={"manifest_digest":c.digest(m),"speech_digest":c.digest(words),
                  "start":0.0,"end":30.0}
            tool.write(root/"catalog"/"a.json",page)
            self.assertEqual(tool.catalog_coverage(root,m,words)["status"],"INCOMPLETE")
            tool.write(root/"catalog"/"b.json",{**page,"start":30.0,"end":60.0})
            result=tool.catalog_coverage(root,m,words)
            self.assertEqual(result["status"],"COMPLETE")
            self.assertEqual(result["agent_read_status"],"NOT_MEASURED")

    def test_output_inspections_reject_stale_hash_and_require_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,start,end in (("a",0.,20.),("b",20.,32.)):
                folder=root/"inspection"/name
                folder.mkdir(parents=True)
                (folder/"contact.jpg").write_bytes(b"fixture-image")
                (folder/"audio.wav").write_bytes(b"fixture-audio")
                tool.write(folder/"inspection.json",{"media_sha256":"output-hash",
                    "time_space":"output","start":start,"end":end,
                    "contact_sha256":tool.sha(folder/"contact.jpg"),"audio_sha256":tool.sha(folder/"audio.wav")})
            self.assertEqual(tool.review_inspections(root,{"inspection_ids":["a"]},
                             "output-hash",32.)["status"],"INCOMPLETE")
            result=tool.review_inspections(root,{"inspection_ids":["a","b"]},"output-hash",32.)
            self.assertEqual(result["status"],"COMPLETE")
            self.assertFalse(result["visual_or_listening_proof"])
            with self.assertRaisesRegex(ValueError,"inspection_binding_mismatch"):
                tool.review_inspections(root,{"inspection_ids":["a"]},"stale-output",32.)
            (root/"inspection"/"a"/"audio.wav").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"inspection_binding_mismatch"):
                tool.review_inspections(root,{"inspection_ids":["a"]},"output-hash",32.)

    def test_revision_limit_and_other_render_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            with self.assertRaisesRegex(ValueError,"repair_limit"):
                tool.revision_path(root,"clip-01",3)
            with self.assertRaisesRegex(ValueError,"clip_id"):
                tool.revision_path(root,"../escape",0)
            folder=tool.revision_path(root,"clip-02",0)
            folder.mkdir(parents=True)
            clip={"id":"clip-02","shots":[1]}
            tool.write(folder/"clip.json",clip)
            tool.write(folder/"technical.json",{})
            tool.check_other_renders(root,{"clips":[clip]},"clip-01")
            with self.assertRaisesRegex(ValueError,"edl_other_clip_does_not_match_existing_draft"):
                tool.check_other_renders(root,{"clips":[{"id":"clip-02","shots":[2]}]},"clip-01")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
class CodexNativeMediaTests(unittest.TestCase):
    def test_editor_preview_source_and_crop_use_selected_original_audio(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from studio import editor_preview as workshop
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/"source.mkv"
            tool.run(["ffmpeg","-v","error","-f","lavfi","-i",
                      "testsrc2=size=320x180:rate=24000/1001:duration=1",
                      "-f","lavfi","-i","sine=frequency=300:duration=1:sample_rate=48000",
                      "-f","lavfi","-i","sine=frequency=900:duration=1:sample_rate=48000",
                      "-map","0:v","-map","1:a","-map","2:a","-c:v","libx264","-c:a","pcm_s16le",source])
            m={"source":str(source),"source_sha256":tool.sha(source),"duration":1.,"audio_ordinal":1}
            wide={"id":"source","view":"source","start_frame":7,"end_frame":19,"intent":"fixture"}
            crop={**wide,"id":"crop","view":"compare","center_x":.4,"center_y":.5,
                  "visual_finish":{"preset":"off"}}
            moving={**crop,"id":"moving","crop_keyframes":[
                {"frame":0,"center_x":.4,"center_y":.5},
                {"frame":11,"center_x":.6,"center_y":.5}]}
            plan={"version":workshop.VERSION,"source_sha256":m["source_sha256"],
                  "audio_ordinal":1,"shots":[wide,crop,moving]}
            path=root/"plan.json";tool.write(path,plan)
            args=SimpleNamespace(plan=str(path),name="draft",step=6)
            with patch.object(tool,"load_workspace",return_value=(root,m)):
                result=tool.editor_preview(args)
            self.assertEqual(result["status"],"DRAFT_PREVIEW_ONLY")
            self.assertFalse((root/"renders").exists())
            for shot in result["shots"]:
                self.assertEqual(shot["frames"],12)
                video=root/"editor-previews"/"draft"/shot["preview_file"]
                pcm=tool.run(["ffmpeg","-v","error","-i",video,"-map","0:a:0",
                              "-ac","1","-ar","48000","-f","s16le","-"]).stdout
                samples=array.array("h");samples.frombytes(pcm)
                crossings=sum(a<0<=b for a,b in zip(samples,samples[1:]))
                self.assertGreater(crossings/(len(samples)/48000),750)
                self.assertEqual(shot["full_decode"],"PASS")

    def test_visual_finish_mirror_is_after_crop_and_preserves_frame_clock(self):
        shot={"start_frame":0,"end_frame":6,"center_x":.35,"center_y":.5,
              "visual_finish":{"preset":"off"}}
        mirrored={**shot,"visual_finish":{"preset":"off","mirror":True,
                  "mirror_reason":"test fixture",
                  "mirror_review":{"source_text_clear":True,"screen_direction_safe":True,
                      "character_continuity_safe":True,"asymmetric_details_safe":True}}}
        def hashes(chain):
            result=tool.run(["ffmpeg","-v","error","-filter_threads","2","-f","lavfi","-i",
                             "testsrc2=size=320x180:rate=30:duration=0.2",
                             "-vf",chain,"-frames:v","6","-f","framemd5","-"])
            return [line.rsplit(",",1)[-1].strip() for line in result.stdout.decode().splitlines()
                    if line and not line.startswith("#")]
        plain=hashes(tool.crop_chain(shot))
        actual=hashes(tool.crop_chain(mirrored))
        expected=hashes(tool.crop_chain(shot)+",hflip")
        self.assertEqual(len(actual),6)
        self.assertEqual(actual,expected)
        self.assertNotEqual(actual,plain)
        graded=hashes(tool.crop_chain({**shot,"visual_finish":{"preset":"emotional",
                         "intensity":40,"sharpen":.2,"vignette":True,"grain":True}}))
        self.assertEqual(len(graded),6)
        self.assertNotEqual(graded,plain)

    def test_moving_crop_preview_matches_full_cfr_chain(self):
        shot={"start_frame":300,"end_frame":391,"center_x":.30,"center_y":.5,
              "crop_keyframes":[{"frame":0,"center_x":.30,"center_y":.5},
                                {"frame":90,"center_x":.65,"center_y":.5}]}
        prefix="fps=30,trim=end_frame=91,setpts=N/30/TB,"
        select="select='eq(n,0)+eq(n,15)+eq(n,45)+eq(n,90)'"
        chain=tool.crop_chain(shot)
        def hashes(graph):
            p=tool.run(["ffmpeg","-v","error","-filter_threads","2","-f","lavfi","-i",
                        "testsrc2=size=320x180:rate=24000/1001:duration=3.2",
                        "-vf",graph,"-fps_mode","passthrough","-frames:v","4","-f","framemd5","-"])
            return [line.rsplit(",",1)[-1].strip() for line in p.stdout.decode().splitlines()
                    if line and not line.startswith("#")]
        full=hashes(prefix+chain+","+select)
        sparse=hashes(prefix+select+","+chain)
        self.assertEqual(full,sparse)
        self.assertEqual(len(set(full)),4)

    def test_exact_cfr_frames_and_selected_audio_after_discontinuous_cuts(self):
        with tempfile.TemporaryDirectory(prefix="peakcut-native-production-") as directory:
            root=Path(directory)
            source=root/"source.mkv"
            tool.run(["ffmpeg","-v","error","-f","lavfi","-i",
                      "testsrc2=size=320x180:rate=24000/1001:duration=5",
                      "-f","lavfi","-i","sine=frequency=300:sample_rate=48000:duration=5",
                      "-f","lavfi","-i","sine=frequency=900:sample_rate=48000:duration=5",
                      "-map","0:v","-map","1:a","-map","2:a","-c:v","libx264",
                      "-preset","ultrafast","-c:a","pcm_s16le",source])
            m={"source":str(source),"audio_ordinal":1}
            clip={"shots":[{"start_frame":7,"end_frame":37,"center_x":.4,"center_y":.5},
                           {"start_frame":51,"end_frame":83,"center_x":.65,"center_y":.5}]}
            tool.make_base(root,m,clip,{"duration":62/30},None,"libx264")
            result=root/"base.mp4"
            self.assertEqual(tool.measure_video(result,62)["full_decode"],"PASS")
            raw=tool.run(["ffmpeg","-v","error","-ss","0.2","-i",result,"-t","0.5",
                          "-map","0:a:0","-ac","1","-ar","8000","-f","s16le","-"]).stdout
            samples=array.array("h",raw)
            hz=sum(a<=0<b for a,b in zip(samples,samples[1:]))/(len(samples)/8000)
            self.assertTrue(850<hz<950,hz)


if __name__=="__main__":
    unittest.main()
