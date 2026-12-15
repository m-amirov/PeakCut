"""Optional pinned local YOLOX-S, with explicit HOG fallback. No network I/O."""
from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import threading

import numpy as np

from . import visual_body_v1 as body

MODEL_NAME = 'object_detection_yolox_2022nov.onnx'
MODEL_SHA256 = 'c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063'
MODEL_BYTES = 35858002
MODEL_REVISION = '0b263e423d012606b83d1f81238d11c177da2b9c'
MODEL_URL = ('https://media.githubusercontent.com/media/opencv/opencv_zoo/'+MODEL_REVISION+
             '/models/object_detection_yolox/'+MODEL_NAME)
SCREEN_CLASSES = {62, 63, 67}  # COCO TV, laptop, cell phone; not a poster classifier.
_LOCK = threading.RLock()


def preprocess(bgr):
    import cv2
    h,w=bgr.shape[:2]
    if h<=0 or w<=0: raise ValueError('empty image')
    ratio=min(640/h,640/w)
    nh,nw=max(1,int(h*ratio)),max(1,int(w*ratio))
    image=np.full((640,640,3),114.,dtype=np.float32)
    image[:nh,:nw]=cv2.resize(bgr[:,:,::-1],(nw,nh),interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(image.transpose(2,0,1)[None]),(nw,nh)


def decode(output, image_extent, *, threshold=.50):
    """Strict raw 640x640 YOLOX-S head contract (three strides, 80 COCO classes)."""
    out=np.asarray(output,dtype=np.float32)
    if out.shape!=(1,8400,85) or not np.isfinite(out).all():
        raise ValueError('unexpected YOLOX output contract')
    nw,nh=image_extent
    if not (0<nw<=640 and 0<nh<=640): raise ValueError('invalid input extent')
    grids=[]; strides=[]
    for stride in (8,16,32):
        y,x=np.mgrid[:640//stride,:640//stride]
        grids.append(np.stack((x,y),axis=-1).reshape(-1,2)); strides.extend([stride]*x.size)
    grid=np.concatenate(grids); stride=np.asarray(strides)[:,None]
    raw=out[0]; classes=raw[:,5:].argmax(axis=1)
    scores=raw[:,4]*raw[np.arange(len(raw)),5+classes]
    candidates=[]
    for i in np.flatnonzero((scores>=threshold)&np.isin(classes,[0,*SCREEN_CLASSES])):
        cx,cy=(raw[i,:2]+grid[i])*stride[i,0]
        bw,bh=np.exp(np.clip(raw[i,2:4],-12,9))*stride[i,0]
        x,y=max(0.,cx-bw/2),max(0.,cy-bh/2); x2,y2=min(nw,cx+bw/2),min(nh,cy+bh/2)
        if x2<=x or y2<=y: continue
        # Reject mostly padded boxes; keep actual edge-truncated people as spatial evidence only.
        if (x2-x)*(y2-y)/max(1e-6,bw*bh)<.50: continue
        b=body.box(dict(x=x/nw,y=y/nh,w=(x2-x)/nw,h=(y2-y)/nh))
        if b: candidates.append({'box':b,'score':float(scores[i]),'class_id':int(classes[i])})
    kept=[]
    for row in sorted(candidates,key=lambda x:-x['score']):
        if not any(row['class_id']==p['class_id'] and body.iou(row['box'],p['box'])>.45 for p in kept):
            kept.append(row)
    screens=[p['box'] for p in kept if p['class_id'] in SCREEN_CLASSES]
    persons=[]; rejected=0
    for p in kept:
        if p['class_id']!=0: continue
        b=p['box']
        def enclosed(s):
            overlap=max(0.,min(b['x']+b['w'],s['x']+s['w'])-max(b['x'],s['x']))*max(0.,min(b['y']+b['h'],s['y']+s['h'])-max(b['y'],s['y']))
            return overlap/(b['w']*b['h'])>=.60
        if any(enclosed(s) for s in screens): rejected+=1; continue
        persons.append(p)
    return persons[:12],rejected


@lru_cache(maxsize=1)
def _load(path, mtime_ns, size):
    import cv2
    if size!=MODEL_BYTES: raise ValueError('model size mismatch')
    with open(path,'rb') as stream:
        digest=hashlib.sha256()
        for chunk in iter(lambda:stream.read(1024*1024),b''): digest.update(chunk)
    if digest.hexdigest()!=MODEL_SHA256: raise ValueError('model SHA-256 mismatch')
    net=cv2.dnn.readNetFromONNX(path)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net


class LocalPersonDetector:
    def __init__(self, path):
        self.path=Path(path); self.backend='opencv_hog'; self.model_status='NOT_INSTALLED'; self.screen_rejected=0; self.fallback_calls=0
        self.net=None
        if self.path.is_file():
            try:
                stat=self.path.stat()
                with _LOCK: self.net=_load(str(self.path.resolve()),stat.st_mtime_ns,stat.st_size)
                self.backend='opencv_dnn_yolox_s'; self.model_status='SHA256_VERIFIED'
            except Exception as exc:
                self.model_status='UNAVAILABLE_'+type(exc).__name__

    def __call__(self, gray, bgr=None):
        if self.net is not None and bgr is not None:
            try:
                blob,extent=preprocess(bgr)
                with _LOCK:
                    self.net.setInput(blob); output=self.net.forward()
                rows,rejected=decode(output,extent)
                self.screen_rejected+=rejected
                return rows
            except Exception as exc:
                # No silent fallback after a model/runtime failure: evidence is unavailable.
                self.model_status='INFERENCE_FAILED_'+type(exc).__name__
                return []
        if self.net is not None:
            return []  # Do not silently run a colour-trained model on grayscale.
        self.fallback_calls+=1
        return body.detect_people(gray)

    def report(self):
        return {'backend':self.backend,'model_status':self.model_status,'model_sha256':MODEL_SHA256 if self.net is not None else None,
                'screen_overlap_rejected':self.screen_rejected,'hog_calls':self.fallback_calls,
                'live_person_proof':'NOT_MEASURED','poster_discrimination':'NOT_IMPLEMENTED'}
