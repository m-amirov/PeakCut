import tempfile
import unittest
from pathlib import Path
import numpy as np
from studio import visual_person_detector as det


class LocalPersonDetectorTests(unittest.TestCase):
    def test_letterbox_rgb_values(self):
        bgr=np.zeros((100,200,3),np.uint8); bgr[:]=[10,20,30]
        blob,extent=det.preprocess(bgr)
        self.assertEqual(blob.shape,(1,3,640,640)); self.assertEqual(extent,(640,320))
        self.assertEqual(blob[0,:,0,0].tolist(),[30.,20.,10.])
        self.assertEqual(blob[0,:,500,0].tolist(),[114.,114.,114.])

    def output(self, screen=False):
        out=np.zeros((1,8400,85),np.float32)
        # Stride-8 grid cell (20,15), person center 160,120; box 80x160.
        i=15*80+20; out[0,i,:4]=[0.,0.,np.log(10),np.log(20)]; out[0,i,4]=.95; out[0,i,5]=.95
        if screen:
            j=15*80+21; out[0,j,:4]=[-1.,0.,np.log(15),np.log(25)]; out[0,j,4]=.95; out[0,j,5+62]=.95
        return out

    def test_person_normalized_to_original_unpadded_extent(self):
        rows,rejected=det.decode(self.output(),(640,320))
        self.assertEqual(len(rows),1); self.assertEqual(rejected,0)
        b=rows[0]['box']; self.assertAlmostEqual(b['x'],.1875,places=5); self.assertAlmostEqual(b['h'],.5,places=5)

    def test_screen_enclosure_is_rejected_not_live_identity(self):
        rows,rejected=det.decode(self.output(True),(640,320))
        self.assertEqual(rows,[]); self.assertEqual(rejected,1)

    def test_bad_output_contract_rejected(self):
        with self.assertRaises(ValueError): det.decode(np.zeros((1,100,6)),(640,320))

    def test_missing_and_invalid_model_are_not_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/det.MODEL_NAME
            d=det.LocalPersonDetector(path); self.assertEqual(d.model_status,'NOT_INSTALLED')
            path.write_bytes(b'wrong')
            d=det.LocalPersonDetector(path); self.assertTrue(d.model_status.startswith('UNAVAILABLE_'))
            self.assertIsNone(d.report()['model_sha256']); self.assertEqual(d.report()['live_person_proof'],'NOT_MEASURED')


if __name__=='__main__': unittest.main()
