"""Measure complete scenes under three measured camera sensitivities.
The 2.4 Qingdao results used ideal RGB. No reuse of their scores here.
"""
import sys,ctypes as ct
sys.path.append('checkpoints/film-24/reproduce')
from external import native,r,names,p
from hsi import qingdao,exposure,metrics,Model,direct,delta,getnet,cv,to709,encode,nm
import numpy as np,csv,statistics
from pathlib import Path
render=Model('tap25')
through=Model('tap25ir')
def image(model,k,scene,meta,kw):
    fn=model.d.mobile_mode
    fn.argtypes=[ct.c_void_p]
    fn.restype=None
    fn(meta.ctypes.data if meta is not None else None)
    try:return model.render(k,scene,**kw)
    finally:fn(None)
def project(cube,grid,norm):
    indices=np.interp(nm,grid,np.arange(len(grid)))
    i=np.minimum(indices.astype(int),len(grid)-2)
    v=(indices-i).astype('f')
    valid=np.isfinite(cube).all(2)&(cube.min(2)>=0)&(cube.max(2)>0)
    ref=cube[:,:,i]*(1-v)+cube[:,:,i+1]*v
    ref[~valid]=0
    return np.ascontiguousarray(ref*norm)
def run():
    rows=[]
    network=getnet()
    for sample,cube,grid in qingdao():
        _,truth,good,norm=exposure(cube,grid)
        ref=project(cube,grid,norm)
        print(sample,'valid',good.sum(),flush=True)
        for idx in (0,2,3):
            s=r.ssf(idx,False)
            matrices=r.recorded(r.profile[idx])
            for t in (False,True):
                w,mat,wb,ccm=r.transform(s,matrices,t,False)
                neutral=r.D@w
                meta=np.ascontiguousarray(np.r_[wb,ccm.ravel(),neutral],'f')
                scene=np.ascontiguousarray((ref@(r.D[:,None]*w))@mat.T,'f')
                if not t:
                    guide=network(encode(cv.resize(scene@to709.T,(384,288),interpolation=cv.INTER_AREA)).astype('f')/255.)
                for k in ([1]if t else [0,2,3]):
                    target=truth[k]
                    kw=dict(grain=0,sd=0,ev100=16,halation=1,nir=(guide if k==2 else None))
                    def inject(ex):
                        return direct(scene,k,np.repeat(ex,3,axis=2)if k==2 else ex,**kw)
                    refDisplay=inject(target)
                    for mode in [False,True]:
                        params=meta if mode else None
                        if k==2:
                            est=image(through,k,scene,params,kw)[:,:,:1]
                        else:
                            out,_=native(k,scene.reshape(-1,3),wb,ccm,neutral,16,False,mode)
                            est=out[:,:3].reshape(scene.shape)
                        rms,mae,tail,med,centered=metrics(est,target,good)
                        actual=image(render,k,scene,params,kw)
                        residual=delta(refDisplay[good],actual[good])
                        # Even with zero grain the physical path cleans shadows
                        # and applies the exposure meter before spectral sampling.
                        # Capture the actual pixels inside the integrated pass.
                        tap=est.copy()
                        if k!=2:
                            fn=render.d.tap
                            fn.argtypes=[ct.c_void_p]
                            fn.restype=None
                            fn(tap.ctypes.data)
                            try:repeated=image(render,k,scene,params,kw)
                            finally:fn(None)
                            assert np.array_equal(repeated,actual)
                        original=float(np.max(abs(inject(est)-actual)))
                        control=inject(tap)
                        maximum=np.max(abs(control-actual))
                        assert np.isfinite(residual).all() and maximum<.00025,(sample,idx,k,mode,maximum)
                        rows.append(dict(scene=sample,device=r.keys[idx]['model'],film=names[k]if k!=2 else 'HIE',
                          mode='auto'if mode else 'standard',valid=int(good.sum()),scale=norm,rms=rms,mae=mae,p95=tail,
                          median=med,centered=centered,deltaE=residual.mean(),p50de=np.median(residual),
                          p95de=np.percentile(residual,95),control=maximum,preprocess=original))
            print(sample,idx,'ok',flush=True)
    with (p/'city.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def report():
    with (p/'city.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==120
    for name in ['GOLD','800T','HIE','K64']:
        summary=[]
        for idx in (0,2,3):
            pair=[]
            for mode in ['standard','auto']:
                data=[t for t in rows if t['device']==r.keys[idx]['model']and t['mode']==mode and t['film']==name]
                assert len(data)==5
                pair.extend([statistics.mean(float(q['rms'])**2 for q in data)**.5,statistics.mean(float(q['deltaE'])for q in data)])
            print(name,idx,np.round(pair,5))
            summary.append(pair)
        print(name,'median [std EV, std DE, auto EV, auto DE]',np.median(summary,axis=0).round(5))
if __name__=='__main__':
    if '--report'not in sys.argv:run()
    report()
