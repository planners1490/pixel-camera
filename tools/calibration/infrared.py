"""Test the bundled LiteRT model against measured NIR, not a JPEG film grade."""
from pathlib import Path
import numpy as np, cv2 as cv, sys,zipfile,io
from PIL import Image
from ai_edge_litert.interpreter import Interpreter
from probe import Model
cv.setNumThreads(2)
z=zipfile.ZipFile('.lab/data/nirscene1.zip')
files=sorted(f for f in z.namelist() if f.endswith('_rgb.tiff'))
work=Path('.lab/work/infrared')
work.mkdir(exist_ok=True)
def srgb(v):
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
def read(k):
    f=files[k]
    a=Image.open(io.BytesIO(z.read(f))).convert('RGB')
    b=Image.open(io.BytesIO(z.read(f.replace('_rgb','_nir')))).convert('L')
    if a.height>a.width:a=a.rotate(90,expand=True);b=b.rotate(90,expand=True)
    return a,b
def inputpair(k):
    a,b=read(k)
    a=np.asarray(a.resize((384,288),Image.Resampling.BILINEAR),'f')/255
    b=np.asarray(b.resize((384,288),Image.Resampling.BILINEAR),'f')/255
    rgb=srgb(a);Y=rgb@np.float32([.2126,.7152,.0722]);ir=srgb(b)
    mask=(a.max(2)<.97)&(b<.97)&(Y>.01)&(ir>.005)
    neutral=mask&(np.ptp(rgb,axis=2)<.12*rgb.max(2))&(Y>.05)&(Y<.7)
    if neutral.sum()<340:return None
    st=np.log2(np.maximum(ir,.0001)/np.maximum(Y,.0001))
    st-=np.median(st[neutral])
    return a,rgb,Y,st.clip(-4,4),mask
def getnet():
    it=Interpreter(model_path='app/src/main/assets/nir.tflite',num_threads=3)
    it.allocate_tensors()
    i,o=it.get_input_details()[0],it.get_output_details()[0]
    def run(x):
        q=np.uint8(np.clip(np.round(x/i['quantization'][0])+i['quantization'][1],0,255))
        it.set_tensor(i['index'],q[None]);it.invoke()
        return (it.get_tensor(o['index'])[0,:,:,0].astype('f')-o['quantization'][1])*o['quantization'][0]*4
    return run
def prepare(keys):
    net=getnet(); model=Model('base')
    for k in keys:
        path=work/f'{k}.npz'
        if path.exists():continue
        pair=inputpair(k)
        if pair is None:continue
        a,rgb,Y,st,m=pair
        base=model.nir(rgb)
        pred=net(a)
        flip=net(a[:,::-1].copy())[:,::-1]
        rot=net(a[::-1,::-1].copy())[::-1,::-1]
        np.savez(path,lookup=base,pred=pred,flip=flip,rot=rot,Y=Y,truth=st,m=m)
        print(k,files[k],flush=True)
def smooth(p,sigma):
    if sigma==0:return p
    return cv.GaussianBlur(p,(0,0),sigma,borderType=cv.BORDER_REPLICATE)
def evaluate(keys):
    results={}
    for k in keys:
        path=work/f'{k}.npz'
        if not path.exists():continue
        t=dict(np.load(path))
        lookup,pred,flip,rot,Y,truth,m=[t[x]for x in ['lookup','pred','flip','rot','Y','truth','m']]
        def score(name,x):
            err=(x-truth)[m]
            results.setdefault(name,[]).append([np.mean(err**2),np.mean(abs(err)),np.mean((err-np.median(err))**2)])
        score('lut',lookup)
        score('base',lookup+.8*smooth(pred-lookup,3))
        score('net',pred)
        for ver,p in [('one',pred),('dual',(pred+flip)*.5),('three',(pred+flip+rot)/3)]:
            for s in [0,1.25,3]:
                for weight in [.8,1]:
                    score(f'{ver}-{s}-{weight}',lookup+weight*smooth(p-lookup,s))
    for n,zr in results.items():
        a,b,c=np.mean(zr,axis=0)
        print(n,len(zr),*np.round([np.sqrt(a),b,np.sqrt(c)],5))
if __name__=='__main__':
    assert sys.argv[1:]==['dev'], 'Development only. Use check_ir.py for native measurements.'
    keys=list(range(4 if sys.argv[1]=='dev' else 9,len(files),10))
    prepare(keys);evaluate(keys)
