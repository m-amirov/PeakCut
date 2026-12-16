"""Short local media smoke; no speech model or provider calls."""
import array
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from tools import codex_production as tool


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
class CodexNativeMediaTests(unittest.TestCase):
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
