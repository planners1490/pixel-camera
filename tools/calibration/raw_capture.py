"""Host-side single-frame DNG replay with the production CFA and film paths.
Native Camera2 dual-illuminant transform checked against an independent
NumPy solution for DNG illuminants A and D65. No burst HDR
reconstruction or substitution of a camera-generated thumbnail.
"""
from pathlib import Path
import numpy as np,rawpy,tifffile,sys,struct,ctypes as ct,cv2 as cv,time
from probe import Model,F,V,I
from pictures import encode,resize,p3to709,to709,work
from PIL import Image
from infrared import getnet
from spectra import lamp,sunlight,xyz
cv.setNumThreads(2)
out=work/'captures'
out.mkdir(exist_ok=True)
def ratio(t):
    x=np.array(t).reshape(-1,2)
    return x[:,0]/x[:,1]
def shading(raw,pattern):
    if 51009 not in raw.tags:return np.ones((2,2,4),'f')
    stream=raw.tags[51009].value
    n=struct.unpack('>I',stream[:4])[0];pos=4
    gain={}
    for _ in range(n):
        tag,version,flag,size=struct.unpack_from('>4I',stream,pos)
        pos+=16
        data=stream[pos:pos+size];pos+=size
        if tag!=9:continue
        top,left=struct.unpack_from('>2I',data)
        mh,mw=struct.unpack_from('>2I',data,32)
        k=(top%2)*2+left%2
        c=pattern[k]
        c=0 if c==0 else 3 if c==2 else (1 if k<2 else 2)
        assert struct.unpack_from('>I',data,72)[0]==1
        gain[c]=np.frombuffer(data,dtype='>f4',count=mw*mh,offset=76).reshape(mh,mw).astype('f')
    if gain:
        assert len(gain)==4
        return np.stack([gain[c]for c in range(4)],axis=-1)
    return np.ones((2,2,4),'f')
def colour(tags,t):
    def matrix(i):
        return ratio(tags[i].value).reshape(3,3) if i in tags else np.eye(3)
    wt=(1/3200-1/6504)/(1/2856-1/6504) if t else 0
    mix=lambda i:matrix(i)*wt+matrix(i+1)*(1-wt)
    bal=ratio(tags[50727].value) if 50727 in tags else np.ones(3)
    camera=np.diag(bal)@mix(50723)@mix(50721)
    white=(lamp if t else sunlight)@xyz
    white/=white[1]
    raw_white=camera@white
    wb=raw_white[1]/raw_white
    assert np.all((wb>.2)&(wb<8)),wb
    to2020=np.array([[1.716651,-.355671,-.253366],[-.666684,1.616481,.015769],[.017640,-.042771,.942103]])
    convert=to2020@np.linalg.inv(camera)@np.diag(raw_white)
    ccm=to709@(convert/convert.sum(1,keepdims=True))
    native=ct.CDLL('.lab/bin/sensor.dylib').calibration
    native.argtypes=[I,I,I,V,V,V]
    native.restype=I
    first,second=tags[50778].value,tags[50779].value
    assert (first,second)==(17,21)
    # Camera2's per-unit calibration already reaches device sensor space.
    # DNG splits off the analog balance as another diagonal matrix.
    fields=np.array([matrix(50721),np.diag(bal)@matrix(50723),matrix(50722),np.diag(bal)@matrix(50724)],'f')
    gain=np.ones(4,'f')
    forward=np.eye(3,dtype='f')
    assert native(t,first,second,fields.ctypes.data,gain.ctypes.data,forward.ctypes.data)==1
    err=max(abs(gain-wb[[0,1,1,2]]).max(),abs(forward-ccm).max())
    assert err<1.e-5,err
    print('native color vs NumPy max difference %.8g'%err)
    return gain,forward
def decode(filename,light,cap=0):
    f=tifffile.TiffFile(filename);p=f.pages[0];tags=p.tags
    ex=tags[34665].value
    sec=ratio(ex['ExposureTime'])[0];fn=ratio(ex['FNumber'])[0]
    ev=np.log2(fn*fn/sec*100/ex['ISOSpeedRatings']) if fn>0 else 4
    turn={1:0,3:2,6:3,8:1}[tags[274].value]
    info=next(r for r in p.pages if 33422 in r.tags)
    wb,ccm=colour(tags,light)
    with rawpy.imread(filename) as r:
        pattern=np.array(r.raw_pattern.flat)
        cfa={(0,1,1,2):0,(1,0,2,1):1,(1,2,0,1):2,(2,1,1,0):3}[tuple(np.where(pattern==3,1,pattern))]
        black=np.array(r.black_level_per_channel)[pattern]
        white=r.white_level
        g=shading(info,pattern)
        raw=np.ascontiguousarray(r.raw_image_visible,dtype=np.uint16).copy()
    if cap and raw.shape[1]>cap:
        # Downsample each CFA subgrid separately for a 50MP source.
        hh,ww=raw.shape[0]//4,raw.shape[1]//4
        down=np.empty((hh*2,ww*2),np.uint16)
        for i in (0,1):
            for j in (0,1):down[i::2,j::2]=cv.resize(raw[i::2,j::2],(ww,hh),interpolation=cv.INTER_AREA)
        raw=down
    h,w=raw.shape
    sensor_tags=info.tags if 51041 in info.tags else tags
    noise=np.array(sensor_tags[51041].value if 51041 in sensor_tags else [.0002,1e-6]).reshape(-1,2)
    noise=noise[np.minimum(np.where(pattern==3,1,pattern),len(noise)-1)]
    meta=np.array([white,*black,*wb,*ccm.ravel(),*noise.T.ravel()],'f')
    lib=ct.CDLL('.lab/bin/sensor.dylib')
    lib.demosaic.argtypes=[V,I,I,I,V,V,I,I,V,V];lib.demosaic.restype=F
    uv=np.zeros(2,'f')
    if 50728 in tags:
        neutral=ratio(tags[50728].value).astype('f')
        lib.scene_white.argtypes=[I,V,V,V,V]
        lib.scene_white.restype=None
        lib.scene_white(light,wb.ctypes.data,ccm.ctypes.data,neutral.ctypes.data,uv.ctypes.data)
    elif 50729 in tags:
        x,y=ratio(tags[50729].value)
        uv[:]=np.array([4*x,9*y])/(3-2*x+12*y)
    print('scene white uv',uv.round(5),'per-site variance offsets',noise[:,1],flush=True)
    rgb=np.empty((h,w,3),'f');preview=np.empty((288,384,3),np.uint8)
    scale=lib.demosaic(raw.ctypes.data,w,h,cfa,meta.ctypes.data,g.ctypes.data,g.shape[1],g.shape[0],rgb.ctypes.data,preview.ctypes.data)
    print(tags[272].value,'native',w,h,'rot',turn,'WB',wb.round(3),'shading',g.shape,'EV100',round(ev,2),'preview gain',round(scale,4),flush=True)
    assert np.all(np.isfinite(rgb))
    name=Path(filename).stem
    Image.fromarray(np.rot90(preview,turn)).save(out/f'{name}-reference{int(light)}.png')
    sd=2*np.sqrt(noise[:,1].mean()*(.0625*wb[0]**2+.36+.0225*wb[3]**2))
    f.close()
    return rgb,turn,ev,preview,scale,sd,uv
def render(filename,indices,limit=0):
    model=Model('new')
    name=Path(filename).stem
    for tungsten in (False,True):
        use=[k for k in indices if (k==1)==tungsten]
        if not use:continue
        rgb,turn,ev,guide,scale,sd,uv=decode(filename,tungsten,limit)
        for k in use:
            opts={}
            t=time.monotonic()
            if k==2:
                net=getnet()
                opts=dict(nir=net(guide.astype('f')/255.),nir_exposure=scale)
            lin=model.render(k,rgb,ev100=ev,sd=sd,uv=uv,**opts)
            print('stock',k,'seconds %.2f'%(time.monotonic()-t),'P3 percentiles',np.percentile(lin[::4,::4],[.01,5,50,95,99.99]).round(4),flush=True)
            im=np.empty(lin.shape,np.uint8)
            for a,b in zip(np.array_split(im,40),np.array_split(lin,40)):
                a[:]=encode(b@p3to709.T)
            del lin
            Image.fromarray(np.rot90(im,turn)).save(out/f'{name}-{k}.jpg',quality=97,subsampling=0)
            del im
        del rgb
if __name__=='__main__':
    names=sys.argv[1:]
    cap=0
    if names and names[0].startswith('--cap='):
        cap=int(names.pop(0).split('=')[1])
    for name in names:
        filename,ks=name.split(':')
        render(filename,list(map(int,ks)),cap)
