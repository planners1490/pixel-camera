"""Decode actual arm64 app outputs and compare to the C++ translation unit.
NIR replay covers both an independent host inference and identical-net control.
"""
import sys
sys.path.append("checkpoints/film-24/reproduce")
from science_env import *
out=Path("checkpoints/film-25/validation")
from replay_inputs import lab,assets
from infrared import getnet
from PIL import Image,ImageCms
import os,sys,time,hashlib
P=ct.c_void_p
dll=ct.CDLL('.lab/bin/replay25.dylib')
dll.small.argtypes=[P]*5;dll.small.restype=ct.c_float
dll.shot.argtypes=[ct.c_int]+[P]*4+[ct.c_float,P,P,P];dll.shot.restype=ct.c_int
colorspace=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
def ptr(a):return a.ctypes.data if a is not None else None
def fixture(name):
    with (assets/(name+'.graw')).open('rb')as g:
        head=np.fromfile(g,'<i4',8)
        w,h,_,sw,sh,*_=head
        meta=np.fromfile(g,'<f4',53)
        shade=np.fromfile(g,'<f4',sw*sh*4)
        raw=np.fromfile(g,'<u2').reshape(h,w)
    return head,meta,shade,raw
def guide_for(inputs):
    a=np.empty((288,384,3),'u1')
    gain=dll.small(*inputs,ptr(a))
    assert gain>0
    fn=getnet()
    net=np.ascontiguousarray(fn(a.astype('f')/255.),'f')
    return a,gain,net
def result(k,head,inputs,gain,net,raw_out=None):
    h,w=(head[1],head[0])if head[5]%180==0 else (head[0],head[1])
    output=np.zeros((h,w,4),'u1')
    ok=dll.shot(k,*inputs,gain if k==2 else 1,ptr(net)if k==2 else None,ptr(output),ptr(raw_out))
    assert ok and output[:,:,3].min()==255
    return output
def jpeg(image,path):
    table=np.arange(256,dtype='f')/255
    lin=np.where(table<=.04045,table/12.92,((table+.055)/1.055)**2.4)
    b=np.empty((*image.shape[:2],3),np.uint8)
    for src,dst in zip(np.array_split(image,50),np.array_split(b,50)):
        dst[:]=encode(lin[src[:,:,:3]]@p3to709.T)
    Image.fromarray(b).save(path,quality=97,subsampling=0,icc_profile=colorspace)
def compare(name,rows):
    f=fixture(name)
    head=f[0];w,h=head[:2]
    inputs=list(map(ptr,f))
    a,gain,net=guide_for(inputs)
    def load(s,dtype='u1'):return np.fromfile(lab/'results'/(name+'-'+s),dtype)
    def record(k,x,y):
        assert x.shape==y.shape
        d=abs(x.astype('f')-y.astype('f'))
        item=dict(set=name,case=k,samples=d.size,mean=float(d.mean(dtype=np.float64)),nonzero=float(np.count_nonzero(d)/d.size),
            over_one=int(np.count_nonzero(d>1)),p999=float(np.percentile(d,99.9)),maximum=float(d.max()),sha256_android=hashlib.sha256(y.tobytes()).hexdigest())
        rows.append(item)
        print(name,k,'MAE %.8g changed %.7g >1 %d max %.6g'%(item['mean'],item['nonzero'],item['over_one'],item['maximum']),flush=True)
    record('preview',a,load('preview').reshape(a.shape))
    apknet=load('nir','<f4').reshape(net.shape)
    record('neural_EV',net,apknet)
    raw=np.empty((h,w),np.uint16)
    for k in [0,3,1,2]:
        host=result(k,head,inputs,gain,net,raw if k==0 else None)
        if k==0:record('bayer',raw,load('bayer','<u2').reshape(h,w))
        apk=load(str(k)+'.rgba').reshape(host.shape)
        assert np.all(apk[:,:,3]==255) and apk[:,:,:3].std()>5
        record('stock'+str(k),host[:,:,:3],apk[:,:,:3])
        if k==2:
            same=result(k,head,inputs,gain,apknet)
            record('stock2_identical_guide',same[:,:,:3],apk[:,:,:3])
        jpeg(apk,lab/'results'/(name+'-'+str(k)+'.jpg'))
if __name__=='__main__':
    items=[]
    for name in sys.argv[1:] or ['small','native']:compare(name,items)
    with (out/'android-replay.csv').open('w')as g:
        writer=csv.DictWriter(g,fieldnames=list(items[0]))
        writer.writeheader();writer.writerows(items)
