"""Study smooth residuals of the fixed NIR guide using the old training split.
Keep the final one-in-ten EPFL subset entirely out of fitting and selection.
"""
from infrared import getnet,inputpair,files,work,Model,cv
from ir_fusion import bilateral
import numpy as np
from pathlib import Path
cache=Path('.lab/work/ir-training.npz')
def features(rgb,y,lut,raw):
    delta=bilateral(raw-lut,y,lut)
    src=lut+.86*delta
    neutral=(np.ptp(rgb,axis=2)<.12*rgb.max(2))&(y>.05)&(y<.7)
    offset=np.median(src[neutral]) if neutral.sum()>=src.size//320 else 0
    src-=.5*np.clip(offset,-1,1)
    r,g,b=np.moveaxis(rgb,2,0)
    s=np.maximum(r+g+b,.001)
    u=(r-g)/s;v=(b-.5*(r+g))/s
    l=np.log2(np.maximum(y,.002))
    k3=np.array([.25,.5,.25],'f')
    hp=l-cv.sepFilter2D(l,-1,k3,k3,borderType=cv.BORDER_REPLICATE)
    sat=np.hypot(u,v)
    h=(l+2.5)*.4
    return np.stack([src,lut,h,u*4,v*3,sat*3,src*abs(src),src*h,h*h,src*u*4,src*v*3,src*sat*3,
                     u*h*4,v*h*3,h*sat*3,abs(u)*4,abs(v)*3,u*v*12,u*u*16,v*v*9,hp,np.ones_like(src)],axis=-1)
def collect():
    if cache.exists():
        with np.load(cache) as z:return z['data'],z['ids']
    rng=np.random.default_rng(237216)
    net=getnet(); base=Model('base');rows=[];ids=[]
    for i in range(len(files)):
        if i%10==9:continue
        item=inputpair(i)
        if not item: continue
        enc,rgb,y,truth,mask=item
        raw=net(enc)
        lut=base.nir(rgb)
        f=features(rgb,y,lut,raw)
        inds=rng.choice(np.flatnonzero(mask.ravel()),2048)
        edge=(np.abs(y-cv.blur(y,(3,3)))>.08*y)
        rows.append(np.concatenate([f,truth[...,None],edge[...,None].astype('f')],2).reshape(-1,f.shape[2]+2)[inds])
        ids.append(i)
        if i%40==0:print('scene',i,flush=True)
    z=np.stack(rows)
    np.savez(cache,data=z,ids=ids)
    return z,np.array(ids)
def fit(a,cols,reg):
    x=a[:,:,:-2].reshape(-1,a.shape[-1]-2)[:,cols].astype(float)
    res=(a[:,:,-2]-a[:,:,0]).ravel()
    w=np.ones(len(res))
    for t in range(4):
        b=x.T*w
        beta=np.linalg.solve(b@x+np.eye(len(cols))*reg*len(w),b@res)
        w=1/np.sqrt(1+((res-x@beta)/.7)**2)
    out=np.zeros(a.shape[-1]-2)
    out[cols]=beta
    return out
def evaluate():
    d,ids=collect()
    tr=d[ids%5!=4];test=d[ids%10==4]
    print('scenes',len(tr),len(test))
    def score(x,beta):
        y=x[:,:,0]+np.clip(x[:,:,:-2]@beta,-.45,.45)
        e=y-x[:,:,-2]
        return np.round([np.mean(e**2)**.5,np.mean(abs(e)),np.mean((e-np.median(e,axis=1)[:,None])**2)**.5,np.mean(e[x[:,:,-1]>0]**2)**.5],5)
    print('no residual',score(tr,np.zeros(d.shape[-1]-2)),score(test,np.zeros(d.shape[-1]-2)))
    for name,k in [('scale',[0,1,6,7]),('guide',[0,1,6,7,20]),('colour',list(range(0,8))),('quad',list(range(20))),('quad+detail',list(range(22)))]:
        for reg in [.002,.02,.2]:
            v=fit(tr,k,reg)
            print(name,reg,score(tr,v),score(test,v),v.round(4).tolist(),flush=True)
if __name__=='__main__':evaluate()
