import tempfile
import unittest
import wave
from pathlib import Path
from studio import speech_reference as r


class SpeechReferenceTests(unittest.TestCase):
    def fixture(self):
        row={"index":0,"start":10.,"end":11.,"audio_sha256":"a",
             "hypotheses":{k:[{"w":"да"}] for k in r.HYPOTHESES}}
        report={"audit_sha256":"audit","windows":[row]}
        ref={"version":r.VERSION,"audit_sha256":"audit","report_sha256":"report",
             "windows":[{"index":0,"start":10.,"end":11.,"audio_sha256":"a",
                         "text":"да","human_listened":True,"evidence":"human"}]}
        return report,ref

    def test_scoring_saved_hypotheses_without_inference(self):
        report,ref=self.fixture()
        result=r.score_saved(report,ref,"report","audit")
        self.assertEqual(result["metrics"]["whisper"]["wer"],0)
        self.assertEqual(result["semantic_acceptance"],"NOT_RUN")
        self.assertEqual(result["automatic_rewrites"],0)
        with self.assertRaisesRegex(ValueError,"reference_report_binding"):
            r.score_saved(report,ref,"changed","audit")

    def test_unverified_or_blank_reference_rejected(self):
        report,ref=self.fixture()
        ref["windows"][0]["human_listened"]=False
        with self.assertRaises(ValueError):
            r.score_saved(report,ref,"report","audit")
        ref["windows"][0].update(human_listened=True,text="")
        with self.assertRaises(ValueError):
            r.score_saved(report,ref,"report","audit")

    def test_pcm_core_crop_exact_samples(self):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"context.wav"; dst=Path(d)/"core.wav"
            data=b"\x01\x00"*16000+b"\x02\x00"*16000
            with wave.open(str(src),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"))
                f.writeframes(data)
            self.assertEqual(r.crop_core(src,dst,9.,10.,11.),1.)
            with wave.open(str(dst),"rb") as f:
                self.assertEqual(f.readframes(16000),b"\x02\x00"*16000)

    def test_page_hides_hypotheses_and_escapes_script(self):
        manifest={"windows":[{"index":0,"start":1.,"end":2.,
                              "context_file":"context.wav","core_file":"core.wav"}],
                  "clip_id":"</script><script>unsafe</script>"}
        page=r.review_html(manifest)
        self.assertNotIn("</script><script>unsafe",page)
        self.assertIn("core.wav",page)
        self.assertIn("reference.json",page)


if __name__=="__main__":
    unittest.main()
