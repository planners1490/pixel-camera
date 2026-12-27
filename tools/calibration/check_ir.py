"""Compare the shipping C++ IR predictor against EPFL measured near-infrared ratios."""
from infrared import *
from pictures import to709
import json
def evaluate_native(keys,group):
    rows=[]
    libs=[Model(name)for name in ('base','new')]
    for k in keys:
        path=work/f'{k}.npz'
        if not path.exists(): continue
        d=dict(np.load(path))
        a,rgb,Y,st,m=inputpair(k)
        p=rgb@np.linalg.inv(to709).T
        edge=np.abs(Y-cv.blur(Y,(3,3)))>.08*Y
        z=[]
        for lib in libs:
            est=lib.infer(p,d['pred'])
            err=(est-st)[m]
            z.append([np.mean(err**2),np.mean(abs(err)),np.mean((err-np.median(err))**2),np.mean(((est-st)[m&edge])**2)])
        rows.append([k,*np.array(z).ravel().tolist()])
    a=np.array(rows)
    def score(q):
        r=q[:,1:].mean(0).reshape(2,-1)
        r[:,[0,2,3]]=r[:,[0,2,3]]**.5
        return r
    print('n',len(a),'RMS MAE centred-RMS edges-RMS (stops)',score(a).round(6))
    rng=np.random.default_rng(1337)
    effects=np.asarray([np.diff(score(a[rng.integers(0,len(a),len(a))]),axis=0)[0] for _ in range(5000)])
    print('paired scene bootstrap, 95% interval (new minus previous)',np.percentile(effects,[2.5,97.5],axis=0).round(6))
    print('improved RMS scenes',int(np.sum(a[:,1]>a[:,5])))
    np.savetxt('.lab/work/nir-'+group+'.csv',a,delimiter=',',fmt='%.8g',header='file index,old MSE,old MAE,old centered MSE,old edge MSE,new MSE,new MAE,new centered MSE,new edge MSE')
if __name__=='__main__':
    group=sys.argv[1]
    assert group in ('dev','final')
    keys=list(range(4 if group=='dev' else 9,len(files),10))
    prepare(keys)
    evaluate_native(keys,group)
