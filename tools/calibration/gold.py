"""Measure the three LED scans from DhaliwalX/gold200-dataset, CC BY-SA 4.0.
Run from the Grain project root. Input layout is the original ZIP extract.
The independent digital RAW is decoded in linear Rec.2020 with daylight WB.
"""
from pathlib import Path
import sys, json
import rawpy
import numpy as np
import cv2 as cv
cv.setNumThreads(3)
root=Path('.lab/data/gold200-dataset-2026-10-14')
work=Path('.lab/work')
channels=['red','green','blue']
def scan(path,c):
    with rawpy.imread(str(path)) as r:
        assert list(r.raw_pattern.flat)==[0,1,3,2]
        v=r.raw_image_visible.astype(np.float32)-r.black_level_per_channel[0]
        if c==1: return .5*(v[::2,1::2]+v[1::2,::2])
        return v[c//2::2,c//2::2].copy()
def decode(n):
    fn=next(root.glob(f'digital/frame{n}*.ARW'))
    with rawpy.imread(str(fn)) as r:
        im=r.postprocess(use_camera_wb=False,use_auto_wb=False,output_color=rawpy.ColorSpace.Rec2020,output_bps=16,
                         gamma=(1,1),no_auto_bright=True,half_size=True,user_flip=0).astype(np.float32)/65535
        print('digital',n, np.percentile(im,[1,50,99,99.9,100]),(im.max(2)>.999).mean(),flush=True)
        np.save(work/f'rgb{n}.npy',im)
        cv.imwrite(str(work/f'digital{n}.png'),np.uint8(np.clip(cv.resize(im[:,:,::-1],(700,467),interpolation=cv.INTER_AREA)*1.7,0,1)**.45*255))
    del im
    for c,led in enumerate(channels):
        fn=next(root.glob(f'film-scans/frame{n}/*-{led}-*.ARW'))
        s=scan(fn,c)
        b=scan(next(root.glob(f'clear-base/*-{led}-*.ARW')),c)
        print(n,led,'scan',np.percentile(s,[.1,50,98,99.9,100]),'base',np.percentile(b,[.1,50,98,99.9,100]),flush=True)
        # Estimate a slow, noise-free illumination field. Never divide by high-frequency grain.
        tiny=cv.resize(b,(176,117),interpolation=cv.INTER_AREA)
        blur=cv.GaussianBlur(tiny,(0,0),3)
        flat=cv.resize(blur,s.shape[::-1],interpolation=cv.INTER_CUBIC)
        t=s/np.maximum(flat,flat.max()*.15)
        np.save(work/f'scan{n}_{c}.npy',t)
        cv.imwrite(str(work/f'scan{n}_{c}.png'),np.uint8(255*np.clip(cv.resize(t,(700,467),interpolation=cv.INTER_AREA)/np.percentile(t,99.7),0,1)**.55))
if __name__=='__main__':
    for n in sys.argv[1:]:decode(n)
