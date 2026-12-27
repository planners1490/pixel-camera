"""Public CS-413 G81 RW2 <> 800T positive TIFF. Local measurement only.
The independent scanner, lens, exposure, proofing and lab tone scale are
unknown. These are comparisons to specific delivered scans, not negatives.
Published corner annotations from the authors' .ccr files are read as eight
numbers, never by deserializing or importing downloaded code.
"""
from pathlib import Path
import ctypes as ct, io, json, logging, pickletools, sys
import cv2 as cv, numpy as np, colour, rawpy,tifffile
from PIL import Image,ImageCms
from scipy.optimize import minimize_scalar
from probe import Model,F,I,V
from spectra import xyz,lamp
from pictures import encode,to709,p3to709,work,resize
cv.setNumThreads(2)
data=Path('.lab/data/pairs800')
cache=work/'paired800'
cache.mkdir(parents=True,exist_ok=True)
# The first five pairings are explicitly described by CS-413. The rest
# were identified by the patch pattern and the illumination booth.
CHARTS=[(487,20),(476,31),(470,35),(471,33),(475,32),
        (478,30),(479,28),(480,27),(481,26),(483,25),(484,23),(485,22),(486,21)]
DEVELOPMENT=[0,1,2,*range(5,13)]

XYZ=colour.RGB_COLOURSPACES['ITU-R BT.2020'].matrix_RGB_to_XYZ
D65=colour.CCS_ILLUMINANTS['CIE 1931 2 Degree Standard Observer']['D65']
sRGB=colour.RGB_COLOURSPACES['sRGB'].matrix_RGB_to_XYZ

def thumb(n,film):
    if film:return cv.imread(str(data/f'film{n}.jpg'))
    with rawpy.imread(str(data/f'P1480{n}.RW2'))as r:
        return resize(r.postprocess(output_bps=8,use_camera_wb=True,half_size=True,user_flip=0)[:,:,::-1],600)
def centers(im,film):
    z=im.astype('f')
    g=np.uint8(.6*z.max(2)+.4*z.mean(2))
    g=cv.GaussianBlur(g,(3,3),.7)
    a=37.5 if film else 32
    pts=[]
    for t in range(6,196,3):
        for poly in cv.findContours((g>t).astype('uint8'),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv.boundingRect(poly)
            if min(w,h)<a*.76 or max(w,h)>a*1.23 or min(w,h)/max(w,h)<.81:continue
            if x<50 or x+w>582 or y<54 or y+h>350 or cv.contourArea(poly)<w*h*.80:continue
            pts.append([x+(w-1)*.5,y+(h-1)*.5])
    coords,ns=[],[]
    for x in pts:
        for group in coords:
            if np.linalg.norm(group[0]-np.asarray(x))<10:
                group.append(x);break
        else:coords.append([x])
    s=[np.median(q,0)for q in coords if len(q)>=2]
    return np.array(s)

def detected(index,film):
    n=CHARTS[index][int(film)]
    im=thumb(n,film)
    v=centers(im,film)
    # The grid is close to horizontal. Recover dark squares by global
    # homography. Neither a simulated nor a film colour enters the RAW mask.
    assert len(v)>=20,(n,len(v))
    spacing=(v[:,1].max()-v[:,1].min())/2
    rows=np.rint((v[:,1]-v[:,1].min())/spacing)
    dx=np.median(np.diff(np.sort(v[:,0]))[np.diff(np.sort(v[:,0]))>17])
    cols=np.rint((v[:,0]-v[:,0].min())/dx)
    indices=np.c_[cols,rows]
    assert len(np.unique(indices,axis=0))==len(indices)
    assert cols.min()==0 and cols.max()<=7 and rows.min()==0 and rows.max()==2
    H,_=cv.findHomography(indices,v,0)
    assert np.max(np.linalg.norm(cv.perspectiveTransform(indices[:,None],H)[:,0]-v,axis=1))<5
    npx=Image.open(data/f'film{n}.TIF').width if film else 4608
    grid=np.stack(np.meshgrid(np.arange(8),np.arange(3)),axis=-1).reshape(24,1,2)
    x=np.linspace(-.2,.2,29)
    xy=grid+np.stack(np.meshgrid(x,x),axis=-1).reshape(1,-1,2)
    return ((cv.perspectiveTransform(xy,H)+.5)*npx/600-.5).astype('f')

def geometry(index,film):
    if index>=5:return detected(index,film)
    label='TE226'if not index else 'bluelight_patches%d'%index
    path=data/(label+('_800t' if film else '_g81' if index else '_G81')+'.ccr')
    ops=pickletools.genops(path.read_bytes())
    values=[float(np.frombuffer(v,'<f8')[0]) for o,v,i in ops if isinstance(v,bytes) and len(v)==8]
    corners=np.asarray(values,'f').reshape(4,2)
    assert np.isfinite(corners).all()
    h,w,a,b=(3,8,180,60)if index else(5,9,260,47)
    src=np.float32([[0,0],[w,0],[0,h],[w,h]])*(a+b)-np.float32([[0,0],[b,0],[0,b],[b,b]])
    H=cv.getPerspectiveTransform(src,corners)
    # Central half of each published square, excluding label and edges.
    xx,yy=np.meshgrid((np.arange(w)*(a+b)+a*.5),(np.arange(h)*(a+b)+a*.5))
    xy=np.array([xx.ravel(),yy.ravel()]).T
    grid=np.linspace(-a*.25,a*.25,29)
    sample=xy[:,None,:]+np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    return cv.perspectiveTransform(sample.astype('f'),H)

def sample(a,locations,original_width):
    q=locations*(a.shape[1]/original_width)
    assert (q.min()>=0 and q[...,0].max()<a.shape[1] and q[...,1].max()<a.shape[0])
    return np.median(cv.remap(a,q,None,cv.INTER_LINEAR),axis=1)
def linear(a):
    a=np.asarray(a,dtype=float)
    return np.where(a<.04045,a/12.92,((a+.055)/1.055)**2.4)
def readfilm(n):
    im=Image.open(data/f'film{n}.TIF')
    profile=ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))
    name=ImageCms.getProfileName(profile).strip()
    assert 'srgb' in name.lower(),name
    return np.array(im.convert('RGB'))
def digital(n):
    # The LibRaw G81 table has one D65 matrix. Keep it fixed at both
    # whites, never use the chart to profile the camera.
    filename=str(data/f'P1480{n}.RW2')
    logger=logging.getLogger('tifffile')
    old=logger.disabled
    try:
        logger.disabled=True
        with tifffile.TiffFile(filename)as t:
            tags=t.pages[0].tags
            ex=tags[34665].value
            assert 'G81' in tags[272].value
            ratio=lambda v:v[0]/v[1]
            iso=tags[23].value if 23 in tags else ex.get('ISOSpeedRatings',0)
            fno=ratio(ex.get('FNumber',(0,1)))
            dt=ratio(ex.get('ExposureTime',(0,1)))
            if min(fno,dt,iso)>0:ev=np.log2(fno**2*100/(dt*iso))
            else:
                ev=8.
                print('G81',n,'missing exposure metadata, use EV100=8',flush=True)
    finally:logger.disabled=old
    with rawpy.imread(filename) as r:
        raw=np.ascontiguousarray(r.raw_image_visible).copy()
        pattern=np.array(r.raw_pattern.flat)
        assert list(pattern)==[2,3,1,0]
        white=r.white_level
        black=np.array(r.black_level_per_channel)[pattern]
        camera=r.rgb_xyz_matrix[:3].astype(float)
        neutral=1/np.asarray(r.camera_whitebalance[:3])
    stock_white=lamp@xyz
    stock_white/=stock_white[1]
    raw_white=camera@stock_white
    wb=(raw_white[1]/raw_white)[[0,1,1,2]]
    m=np.linalg.inv(camera)
    whitexyz=m@neutral
    uv=whitexyz[:2]*[4,9]/(whitexyz@[1,15,3])
    convert=np.linalg.inv(XYZ)@m@np.diag(raw_white)
    ccm=to709@(convert/convert.sum(1,keepdims=True))
    meta=np.array([white,*black,*wb,*ccm.ravel(),*np.zeros(8)],'f')
    lib=ct.CDLL('.lab/bin/sensor.dylib')
    lib.demosaic.argtypes=[V,I,I,I,V,V,I,I,V,V];lib.demosaic.restype=F
    g=np.ones((2,2,4),'f')
    h,w=raw.shape
    scene=np.empty((h,w,3),'f');preview=np.empty((288,384,3),np.uint8)
    lib.demosaic(raw.ctypes.data,w,h,3,meta.ctypes.data,g.ctypes.data,2,2,scene.ctypes.data,preview.ctypes.data)
    assert np.isfinite(scene).all()
    print('G81',n,'EV100 %.3f'%ev,'uv',uv.round(5),'clip fraction',np.mean(raw>=white),flush=True)
    return scene,ev,uv
def score(reference,pred):
    def lab(x):return colour.XYZ_to_Lab(x@sRGB.T,illuminant=D65)
    truth,proj=map(lab,(reference,pred))
    de=colour.delta_E(truth,proj,method='CIE 2000')
    stats=np.r_[np.mean(de),np.median(de),np.percentile(de,90),np.abs(proj-truth).mean(0)]
    return stats,de
def evaluate(index):
    n,k=CHARTS[index]
    target=readfilm(k)
    ref=linear(sample(target,geometry(index,True),target.shape[1])/255.)
    del target
    scene,ev100,uv=digital(n)
    pixels=geometry(index,False)
    tiny=resize(scene,576)
    store={'ref':ref,'camera':sample(scene,pixels,scene.shape[1]),'white':uv}
    result={}
    store['ev100']=ev100
    store['scene']=tiny
    store['patchXY']=pixels*(tiny.shape[1]/scene.shape[1])
    for version in ('base','new'):
        lib=Model(version)
        def patches(x,ev):
            a=lib.render(1,x,grain=0,sd=0,uv=uv,ev100=ev100,ev=ev)
            return (sample(a,pixels,scene.shape[1])@p3to709.T).clip(0,1)
        def loss(delta):
            f=lambda a:np.log2(a@sRGB[1]+.002)
            return np.mean(np.abs(f(patches(tiny,delta))-f(ref)))
        aligned=minimize_scalar(loss,bounds=(-4,4),method='bounded',options={'xatol':.003}).x
        result[version]={'offset':float(aligned),'number':len(ref)}
        for label,delta in [('direct',0.),('aligned',aligned)]:
            prediction=patches(scene,delta)
            stats,de=score(ref,prediction)
            print('CHART',index,version,label,'EV %.3f'%delta,'mean median p90 dE00 and abs L a b',stats.round(3),flush=True)
            store[version+'_'+label]=prediction
            result[version][label]=stats.tolist()
    np.savez(cache/f'chart{index}.npz',**store)
    (cache/f'chart{index}.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':
    assert sys.argv[1] in ('dev','final')
    for i in (DEVELOPMENT if sys.argv[1]=='dev' else [3,4]):evaluate(i)
