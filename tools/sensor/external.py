"""Evaluate the frozen 2.5 tables. Run at the parent of Grain-2.5/.
The only oracle here is a film-sensitivity integral, never a photograph.
"""
import sys,ctypes as ct,hashlib,tarfile,csv,json
from pathlib import Path
import numpy as np
sys.path.insert(0,'checkpoints/film-24/sensor-study')
import measure_sensors as r
from measure_sensors import I,V
p=Path('checkpoints/film-25/validation')
lib=ct.CDLL('.lab/bin/mobile.dylib')
lib.mobile_film.argtypes=[V,I,I,V,V,V]
lib.mobile_film.restype=I
names=['GOLD','800T','HIE-red','K64']
slices=[slice(0,3),slice(0,3),slice(3,4),slice(4,7)]
def materials():
    paths=[r.source/'3269918-munsell380_780_1_glossy.asc.gz',r.source/'3269920-forest380_850_5.tar.gz']
    for fp,key in zip(paths,['80517499c5a2224a907f72353e315051','465f599f671ae8fb668ce65aa8540417']):
        assert hashlib.md5(fp.read_bytes(),usedforsecurity=False).hexdigest()==key
    glossy=np.loadtxt(paths[0])
    assert glossy.shape==(401,1600)
    assert abs(np.diff(glossy,axis=0)).mean()<.002
    chips=[glossy[::5].T]
    groups={'glossy':slice(0,1600),'forest':slice(1600,2656)}
    pos=1600
    with tarfile.open(paths[1])as f:
        for name,n in [('pine',370),('spruce',349),('birch',337)]:
            # Distribution filename is 380; the README and sample lengths
            # give 390–850 nm / 5 nm. Extend two samples at short end only.
            a=np.loadtxt(f.extractfile('./'+name+'.dat')).reshape(n,93)
            assert abs(np.diff(a,axis=1)).mean()<.006
            chips.append(np.pad(a[:,:79],((0,0),(2,0)),mode='edge'))
            groups[name]=slice(pos,pos+n)
            pos+=n
    a=np.vstack(chips)
    assert a.shape==(2656,81) and np.isfinite(a).all() and a.min()>0
    return a,groups

def native(k,x,wb,ccm,neutral,ev,mains,mobile):
    meta=np.array([*wb,*ccm.ravel(),*neutral,ev,mains,mobile],'f')
    assert meta.size==19
    out=np.empty((len(x),4),'f')
    info=np.empty(4,'f')
    assert x.dtype==np.float32 and x.flags.c_contiguous
    ok=lib.mobile_film(x.ctypes.data,len(x),k,meta.ctypes.data,out.ctypes.data,info.ctypes.data)
    assert ok==int(mobile) and np.isfinite(out).all() and np.isfinite(info).all()
    assert out[:,3].min()>=0 and out[:,3].max()<=1
    return out,info

def trial():
    chips,sets=materials()
    refs={t:r.inputs(t,chips,r.ill)[1].reshape(len(r.ill),len(chips),-1) for t in (False,True)}
    rows=[];maxerr=0
    for idx in [0,2,3,13]:
        for group in (['DNG','control']if idx in r.profile else ['control']):
            for taper in [False,True]:
                s=r.ssf(idx,taper)
                F=r.recorded(r.profile[idx])if group=='DNG'else r.standard(s)
                for t in [False,True]:
                    w,mat,wb,ccm=r.transform(s,F,t,False)
                    raw=chips[None,:,:]@(r.ill[:,:,None]*w)
                    rgb=raw@mat.T
                    for j,light in enumerate(r.names):
                        x=np.ascontiguousarray(rgb[j],'f')
                        family=r.family[light]
                        artificial=family in ('LED','FL','HP')
                        stages=['taper']if taper else ['main','missing','r+3','r-3']+(['bright']if artificial else [])
                        for stage in stages:
                            mains=artificial and stage!='bright'
                            ev=6 if mains else 12
                            n=r.ill[j]@w
                            if stage=='missing':n*=0
                            if stage=='r+3':n*=np.array([1.03,1,.97])
                            if stage=='r-3':n*=np.array([.97,1,1.03])
                            white=r.estimate_white(wb,ccm,n,t)
                            for k in ([1] if t else [0,2,3]):
                                truth=refs[t][j,:,slices[k]]
                                assert truth.min()>0
                                a=truth.shape[1]
                                old,_=native(k,x,wb,ccm,n,ev,mains,False)
                                new,info=native(k,x,wb,ccm,n,ev,mains,True)
                                if stage=='main':
                                    ref=r.new.condition(k,x,ev,white,mains)[0]
                                    err=np.max(abs(old[:,:a]-ref[:,:a]))
                                    maxerr=max(maxerr,err)
                                    assert err<2e-5,(idx,group,k,light,err)
                                e=np.log2(np.maximum(np.stack((old,new),-1)[:,:a],1e-7)/truth[:,:,None])
                                for dataset,sl in sets.items():
                                    if dataset not in ('glossy','forest') and stage!='main':continue
                                    delta=e[sl].reshape(-1,2)
                                    rms=np.sqrt(np.mean(delta**2,axis=0))
                                    mae=np.mean(abs(delta),axis=0)
                                    tail=np.percentile(abs(delta),95,axis=0)
                                    bias=np.mean(delta,axis=0)
                                    rows.append(dict(index=idx,device=r.keys[idx]['model'],profile=group,
                                        stage=stage,dataset=dataset,light=light,family=family,film=names[k],
                                        materials=len(e[sl]),channels=a,rms24=rms[0],rms25=rms[1],
                                        mae24=mae[0],mae25=mae[1],p9524=tail[0],p9525=tail[1],
                                        bias24=bias[0],bias25=bias[1],
                                        floor24=(old[sl,:a]<=0).sum(),floor25=(new[sl,:a]<=0).sum(),
                                        support=new[sl,3].mean(),trust=info[1]))
        print('completed',idx,r.keys[idx]['model'],len(rows),flush=True)
    print('max absolute difference between 2.5 standard and 2.4 comparator',maxerr)
    print('nonpositive channel counts including overlapping subsets',sum(q['floor24']for q in rows),sum(q['floor25']for q in rows))
    with (p/'layers.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':trial()
