"""Fit a small neutral-preserving interlayer term against physical LED scans.
Only calibration frames 13 and 17. Nuisance scalars (exposure) are never shipped.
"""
from led import *
from spectra import sample
from scipy.optimize import least_squares
curr=Path('app/src/main/cpp')
def predict(x,params):
    diff=x[:,:,None]-x[:,None,:]
    cross=diff/(1+np.sum(diff**2,axis=(1,2))[:,None,None]/36)**.5
    matrix=np.zeros((3,3));matrix[~np.eye(3,dtype=bool)]=params
    return x+(cross*matrix).sum(axis=2)
def create(n):
    tab=np.load('tools/fit/spectral_prior.npz')['day'][:,:3]
    _,y,g=load(n);rgb=np.load(work/f'tiles{n}.npy')[:,2:5]
    x=sample(tab,rgb)*g/.18
    b=np.load(work/f'paired{n}.npz')['rgb'][::4,::4].reshape(-1,3)
    mean=(sample(tab,b)*g/.18).mean(0)
    return x,y,mean
def experiment():
    lamps=[Led(curr),Led(curr,profile=True)]
    cases=[create(n)for n in [13,17]]
    for ie in [[0],[1],[0,1]]:
        for limit,flare in [(.0000001,.06),(.12,.00000001),(.12,.06)]:
            def err(q):
                result=[]
                for i in ie:
                    x,y,m=cases[i]
                    new=predict(np.log2(x+q[2]*m),q[3:])+q[i]
                    for led in lamps:result.append((led.calc(new)-y).ravel()/np.sqrt(len(y)*2))
                return np.r_[np.concatenate(result),q[3:]*.17,q[2]*.85]
            opt=least_squares(err,np.r_[-.6,-1.2,np.zeros(7)],bounds=([-3,-3,0]+[-limit]*6,[2,2,flare]+[limit]*6),loss='soft_l1',f_scale=.0008)
            q=opt.x
            print(ie,'veiling',round(q[2],4),'mix',q[3:].round(3),flush=True)
            for i,(x,y,m) in enumerate(cases):
                new=predict(np.log2(x+q[2]*m),q[3:])
                print(i,np.array([l.score(new,y)['aligned'][:4]for l in lamps]).round(4).ravel(),flush=True)

def reduced():
    """Constrain the six directional terms. For each nested model refit
    exposure offsets and residual veil using both plausible scanner profiles.
    The camera uses rounded joint estimates with modest shrinkage.
    """
    cases=[create(n)for n in (13,17)]
    lamps=[Led(curr),Led(curr,profile=True)]
    for group in ([0],[1],[0,1]):
        for idx in range(3):
            def param(k):
                a,b=k[3:]
                return [[a,a,0,0,0,0],[0,a,0,0,0,0],[a,a,0,0,0,b]][idx]
            def residual(k):
                out=[]
                for n in group:
                    x,y,m=cases[n]
                    xx=predict(np.log2(x+k[2]*m),param(k))+k[n]
                    for l in lamps:out.append(((l.calc(xx)-y)*np.sqrt(800/len(x))).ravel())
                return np.r_[np.concatenate(out),np.tile(k[2:]*[.8,.22,.22],80)]
            q=least_squares(residual,[-.6,-1.2,.01,.02,.02],
                bounds=([-3,-3,0,0,0],[2,2,.06,.16,.16]),loss='soft_l1',f_scale=.02).x
            print(group,idx,q.round(4),end=' ')
            for x,y,m in cases:
                xx=predict(np.log2(x+q[2]*m),param(q))
                print(np.round([l.score(xx,y)['aligned'][0] for l in lamps],5),end=' ')
            print(flush=True)
if __name__=='__main__':reduced()
