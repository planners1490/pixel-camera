"""Two settings through the same build, compared with 2.4. Lab only."""
from pathlib import Path
import sys,ctypes as ct,cv2 as cv,numpy as np,hashlib
sys.path.insert(0,'checkpoints/film-24/reproduce')
import compare_replay as ref
orig=ref.dll
cur=ct.CDLL('.lab/bin/replay25.dylib')
for n in ('small','shot'):
    fn=getattr(cur,n)
    fn.restype=getattr(orig,n).restype;fn.argtypes=getattr(orig,n).argtypes
path=Path('.lab/work/next')
def panel(name):
    f=ref.fixture(name)
    head=f[0];w,h=head[:2]
    inputs=list(map(ref.ptr,f))
    a,gain,net=ref.guide_for(inputs)
    frames=[]
    for stock in [0,1,2,3]:
        v=[]
        for lib,offset in [(orig,0),(cur,4),(cur,0)]:
            ref.dll=lib
            raw=np.empty((h,w),np.uint16)
            shape=(h,w) if head[5]%180==0 else (w,h)
            image=np.empty((*shape,4),'u1')
            ok=lib.shot(stock+offset,*inputs,gain if stock==2 else 1,ref.ptr(net) if stock==2 else None,ref.ptr(image),ref.ptr(raw))
            assert ok and image[:,:,3].min()==255
            v.append(image)
            if lib==orig:bayer=raw
            else:assert np.array_equal(raw,bayer)
        assert np.array_equal(v[0],v[1]),np.max(abs(v[0].astype('i')-v[1]))
        err=abs(v[1].astype(float)-v[2])[:,:,:3]
        print(name,stock,'standard identical to 2.4 and same Bayer','change mean/p95',round(err.mean(),4),np.percentile(err,95),flush=True)
        images=[]
        for i in (0,2):
            p=path/f'{name}-{stock}-{i}.jpg'
            ref.jpeg(v[i],p)
            images.append(cv.resize(cv.imread(str(p)),(300,226),interpolation=cv.INTER_AREA))
        frames.append(np.vstack(images))
        ref.dll=orig
    cv.imwrite(str(path/f'{name}-versions.png'),np.hstack(frames))
if __name__=='__main__':panel('small')
