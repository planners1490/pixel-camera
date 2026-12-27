"""Descriptive, unpaired scans only. No colour distribution transfer or claims of matched subjects."""
import numpy as np,cv2 as cv
import json,sys,hashlib
from pathlib import Path
from PIL import Image,ImageCms
import io,csv
work=Path('.lab/work')
data=Path('.lab/data')
cv.setNumThreads(2)
def decode(filename):
    im=Image.open(filename)
    if im.info.get('icc_profile') and im.mode=='RGB':
        src=ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))
        im=ImageCms.profileToProfile(im,src,ImageCms.createProfile('sRGB'),outputMode='RGB')
    return np.asarray(im.convert('RGB'),'f')/255
def blocks(a,n=24):
    return a[:a.shape[0]//n*n,:a.shape[1]//n*n].reshape(a.shape[0]//n,n,a.shape[1]//n,n,*a.shape[2:]).mean((1,3)).reshape(-1,*a.shape[2:])
def describe(im):
    h,w=im.shape[:2]
    # Compare all scans at the same nominal sampling on a 36mm gate.
    size=min(800,max(h,w))
    x=cv.resize(im,(round(w*size/max(h,w)),round(h*size/max(h,w))),interpolation=cv.INTER_AREA)
    a=x[14:-14,14:-14]
    y=a@np.float32([.2126,.7152,.0722])
    sat=(a.max(2)-a.min(2))/np.maximum(.03,a.max(2))
    low=cv.GaussianBlur(a,(0,0),1.6)
    b=low@np.float32([.2126,.7152,.0722])
    tone=blocks(b)
    var=blocks(b*b)-tone**2
    ok=(tone>.22)&(tone<.74)
    i=np.where(ok)[0]
    choose=i[np.argsort(var[i])[:max(4,len(i)//12)]]
    high=a-low
    if len(choose)>=3:
        S=np.array([[np.median(blocks(high[:,:,i]*high[:,:,j])[choose])for j in range(3)]for i in range(3)])
        sig=np.sqrt(S.diagonal())
        corr=S/np.maximum(1e-8,sig[:,None]*sig[None,:])
        rms=np.sqrt(np.median(blocks((y-b)**2)[choose]))
        activity=np.sqrt(np.median(np.maximum(0,var[choose])))
        detail=[activity,rms,*corr[np.triu_indices(3,1)]]
    else:detail=[np.nan]*5
    return np.array([w,h,*np.percentile(y,[.5,10,50,90,99.5]),np.mean(y<.007),np.mean(y>.993),np.median(sat),*detail])
def report(paths,name):
    rows=[];seen=set()
    for p in paths:
        im=decode(p)
        key=hashlib.sha256(im.tobytes()).hexdigest()
        if key in seen:continue
        seen.add(key)
        rows.append([p.name,*describe(im)])
    with open(work/(name+'-stats.csv'),'w') as f:
        writer=csv.writer(f)
        writer.writerow(['file','w','h','p005','p10','p50','p90','p995','black','white','medChroma','lowFreqSD','highFreqSD','RG','RB','GB'])
        writer.writerows(rows)
    print(name,len(rows),flush=True)
    print(np.round(np.nanpercentile([q[3:]for q in rows],[25,50,75],axis=0),4))
if __name__=='__main__':
    for name,paths in [('kr',Path('.lab/resume-inputs/kr64_refs').glob('ref*.jpg')),('hie',data.glob('hie-*.jpg')),('tungsten',data.glob('*800-*.jpg'))]:
        report(sorted(paths),name)
