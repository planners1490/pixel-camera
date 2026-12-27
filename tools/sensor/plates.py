"""Build color-managed P3 previews and a neutral digital reference for the CC0 DNGs.
The Android exports remain byte-exact. No film references are inferred here.
"""
from pathlib import Path
import sys, csv,io,json,hashlib
sys.path.append('checkpoints/film-24/reproduce')
from science_env import delta,encode
import rawpy, numpy as np
from PIL import Image,ImageCms
out=Path('checkpoints/film-25')
lab=Path('.lab/work/next')
prev=out/'previews'
p3={'auto':'android-p3','standard':'standard-p3'}
cams=['pxl8pro','pxl7pro','s9','s7edge','p10lite']
source=json.loads((out/'raw.json').read_text())
pixels=json.loads(Path('checkpoints/film-24/sensor-study/raw-metadata.json').read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inputs(cam):
    if cam.startswith('pxl'):
        return Path('.lab/resume-inputs')/(cam+'.dng'),pixels[cam]
    return Path('.lab/data/observer')/(cam+'.dng'),source[cam]
def reduce(im):
    # One linear-light mean per full 16 x 16 tile. Discard right/bottom remnants only.
    w,h=im.size
    t=np.arange(256,dtype='f')/255
    lin=np.where(t<=.04045,t/12.92,((t+.055)/1.055)**2.4)
    ret=np.empty((h//16,w//16,3),'f')
    for row in range(0,h//16,12):
        end=min(h//16,row+12)
        rgb=np.asarray(im.crop((0,row*16,w//16*16,end*16)))
        ret[row:end]=lin[rgb].reshape(end-row,16,w//16,16,3).mean((1,3),dtype=np.float64)
    return ret
def save(im,key,icc):
    im.thumbnail((1800,1540),Image.Resampling.LANCZOS,reducing_gap=2)
    dst=prev/(key+'.jpg')
    im.save(dst,quality=94,subsampling=0,optimize=True,icc_profile=icc)
    return dst
def run():
    prev.mkdir(exist_ok=True)
    space=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    rows=[];summary=[];sources={}
    for cam in cams:
        path,meta=inputs(cam)
        assert digest(path)==meta['sha256'] and meta['license']=='CC0-1.0'
        sources[cam]=dict(model=meta.get('model',meta.get('device')),source=meta.get('source',meta.get('url')),
            license=meta['license'],sha256=meta['sha256'])
        with rawpy.imread(str(path))as raw:
            # RawPy / LibRaw, as-shot WB, standard sRGB with default brightness
            # and no additional creative tone curve. Orientation from the input.
            a=raw.postprocess(use_camera_wb=True,output_color=rawpy.ColorSpace.sRGB,output_bps=8)
        shape=a.shape[:2]
        im=Image.fromarray(a)
        print(cam,'digital',im.size,flush=True)
        save(im,cam+'-ref',space)
        im.thumbnail((310,210),Image.Resampling.LANCZOS)
        im.save(prev/(cam+'-thumb.jpg'),quality=91,icc_profile=space)
        del a,im
        for k in range(4):
            pair=[]
            for mode,folder in p3.items():
                f=out/folder/f'{cam}-{k}.jpg'
                with Image.open(f) as img:
                    w,h=img.size
                    assert (h,w)==shape,(cam,w,h,shape)
                    assert img.format=='JPEG' and img.getexif().get(274,1)==1
                    icc=img.info['icc_profile']
                    profile=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc))).strip()
                    assert 'Display P3'in profile
                    img.load()
                    assert img.quantization[0][:4]==[1,1,1,1]
                    means=reduce(img)
                    assert means.std()>.005
                    pair.append(means)
                    thumb=save(img,f'{cam}-{k}-{mode}',icc)
                    same=''
                    if cam.startswith('pxl')and mode=='standard':
                        same=digest(f)==digest(Path('checkpoints/film-24/android-p3')/f.name)
                        assert same
                    rows.append(dict(input=cam,stock=k,mode=mode,width=w,height=h,icc=profile,
                        full=str(f.relative_to(out)),sha256=digest(f),preview=str(thumb.relative_to(out)),
                        preview_hash=digest(thumb),same_as_24=same))
            diff=delta(*pair)
            assert np.isfinite(diff).all()
            summary.append(dict(camera=cam,stock=k,tiles=diff.size,mean=float(np.mean(diff)),
                p50=float(np.median(diff)),p95=float(np.percentile(diff,95))))
            print(cam,k,summary[-1]['mean'],flush=True)
    for n,q in [('prints',rows),('difference',summary)]:
        with (out/'validation'/(n+'.csv')).open('w',newline='')as f:
            cw=csv.DictWriter(f,fieldnames=list(q[0]));cw.writeheader();cw.writerows(q)
    (out/'validation/dng-sources.json').write_text(json.dumps(sources,indent=2))
if __name__=='__main__':run()
