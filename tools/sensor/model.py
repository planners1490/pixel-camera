"""Calibration grid for normalized mobile camera responses.
This module never reads held-out images, matte/gloss chips or final measurements.
The table holds layer integrals and a support score, no training photographs.
Keep the 2.4 fallback for extrapolation outside the measured material locus.
"""
from pathlib import Path
import sys,numpy as np, hashlib,json
from scipy.spatial import cKDTree
sys.path.insert(0,'tools/calibration')
from spectra import nm, xyz, S,T, observer, grid, surfaces,sun,bb,sunlight,lamp,norm
from illuminants import lights
src=Path('.lab/data/observer')
dev=[1,4,5,6,7,8,9,10,11,12]
reserved=[0,2,3,13]
names=['GOLD','800T','HIE-visible','K64']
sources=[(k,n,q/(q@xyz[:,1]))for k,n,q in lights()]
materials=surfaces()[0]
assert materials.shape==(435,81)
cache=Path('.lab/work/next')
def ssfs(indices=dev):
    curves=[]
    for i in indices:
        s=np.loadtxt(src/f'mobile{i:02d}.txt')
        assert s.shape==(31,3) and s.min()>=0
        curves.append(np.stack([np.interp(nm,np.arange(400,701,10),v,left=0,right=0)for v in s.T],1))
    return np.stack(curves)
def lobes(t):
    ref=sources[4 if t else 1][2]
    W=T if t else S
    return ref,W/(ref@W)
def world(t,phones,ill):
    ref,W=lobes(t)
    P=phones/(ref@phones)[:,None,:]
    color=ill@P
    v=color/color.sum(1,keepdims=True)
    neutral=ill@W
    return v.mean(0),neutral/np.mean(color.sum(1))
# Orthonormal axes in the R+G+B=1 plane. Euclidean distance is preserved.
axis=np.array([[2,0],[-1,1],[-1,-1]],float)/[np.sqrt(6),np.sqrt(2)]
def inputs(t,phones,ls):
    ref,W=lobes(t)
    s=phones/(ref@phones)[:,None,:]
    rad=(materials[None,:,:]*np.asarray(ls)[:,None,:]).reshape(-1,81)
    raw=rad@s
    total=raw.sum(2).ravel()
    pos=raw.reshape(-1,3)@axis/total[:,None]
    return pos,total,rad,W
def learn(t,phones,source=None,width=.013,penalty=.018,count=700,method='bounded',falloff=.029):
    # Every camera's material table is in physical layer coordinates. Project
    # the estimated spectrum through all layers *after* removing its intensity.
    ls=[q for k,n,q in sources[:6]] if source is None else [source]
    pos,tot,rad,W=inputs(t,phones,ls)
    g=grid()
    target=norm(g)@axis
    ref,W=lobes(t)
    white=ref if source is None else source
    ctr,level=world(t,phones,white)
    target=np.vstack([target,ctr@axis])
    tree=cKDTree(pos)
    k=min(len(tot),count)
    result=[];support=[]
    for start in range(0,len(target),96):
        probes=target[start:start+96]
        distance,idx=tree.query(probes,k=k)
        # Floor bandwidth ensures finite slopes at the neutral axis.
        sig=np.minimum(np.maximum(width,.34*distance[:,-1:]),.037)
        shift=(pos[idx]-probes[:,None,:])/sig[:,:,None]
        w=np.exp(-.5*(distance**2-distance[:,:1]**2)/(sig**2))
        w/=w.sum(1,keepdims=True)
        b=np.concatenate([np.ones_like(w[:,:,None]),shift],2)
        wb=b.transpose(0,2,1)*w[:,None,:]
        a=np.linalg.solve(wb@b+np.diag([1e-10,penalty,penalty]),np.broadcast_to([1.,0,0],(len(probes),3))[...,None])
        weights=(a.transpose(0,2,1)@wb)[:,0]
        inv=1/tot[idx]
        mats=rad[idx%len(rad)]
        m=((weights*inv)[:,None,:]@mats)[:,0]
        if method=='bounded':
            # Project local slope toward the nonnegative weighted mean.
            # One factor for the spectrum; never clip each dye independently.
            mu=((w*inv)[:,None,:]@mats)[:,0]
            limit=np.min(np.where(m<0,mu/np.maximum(mu-m,1e-18),1.),1)
            m=mu+(m-mu)*limit[:,None]
        elif method=='positive':
            m=np.maximum(m,0)
        else:raise ValueError(method)
        assert m.min()>-1e-12
        result.append(m@W)
        gap=np.maximum(distance[:,0]-.010,0)
        support.append(np.exp(-.5*(gap/falloff)**2))
    prediction=np.vstack(result);conf=np.concatenate(support)[:-1]
    # Anchor a perfect diffuser at the illuminant, smoothly in chromaticity.
    corr=np.log(level/np.maximum(prediction[-1],1e-10))
    assert np.isfinite(corr).all()
    dist=np.linalg.norm(target[:-1]-target[-1],axis=1)
    paper=np.exp(-.5*(dist/.040)**2)
    prediction=prediction[:-1]*np.exp(corr[None,:]*paper[:,None])
    a=np.maximum(prediction*g.sum(1)[:,None],1e-5)
    if source is None:
        assert abs(a[-1]-1).max()<1e-7
    return a,conf,ctr
def build(name,phones=None,all_sources=True,**kw):
    if phones is None:phones=ssfs()
    values=[]
    for v in [None]+([l for k,n,l in sources]if all_sources else []):
        d,cd,wd=learn(False,phones,v,**kw)
        t,ct,wt=learn(True,phones,v,**kw)
        values.append((np.c_[d,t,cd,ct],np.r_[wd,wt]))
        print('grid',name,len(values),flush=True)
    np.savez(cache/(name+'.npz'),table=np.stack([v[0]for v in values]),center=np.stack([v[1]for v in values]))
if __name__=='__main__':build('cohort')

