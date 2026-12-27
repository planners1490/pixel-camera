"""Development evaluation only. Runs from Grain 2.4 original lab root."""
from model import *
from spectra import chart,sample,inputs as measure
from probe import Model
from illuminants import uv
sys.path.insert(0,'checkpoints/film-24/sensor-study')
from measure_sensors import standard,transform,estimate_white
cpp=Model('new')
slices={0:slice(0,3),1:slice(7,10),2:slice(3,4),3:slice(4,7)}
family=np.array([k for k,n,q in sources])
def probs(w,neutral,ev=12,flicker=False,h=.013,trust=.85):
    prior=[.025,.10,.31,.46,.105] if flicker else ([.10,.32,.30,.21,.07] if ev<=6 else [.66,.28,.025,.025,.01])
    if w is None:
        return np.r_[1.,np.zeros(len(neutral))]
    d2=np.sum((w-neutral)**2,1)
    v=np.array(prior)[family]/np.bincount(family)[family]
    v*=np.exp(-.5*(d2-d2.min())/(h*h))
    a=trust*np.exp(-.5*d2.min()/.045**2)
    return np.r_[1-a,a*v/v.sum()]
def response(z,stock,raw,old,w=None,ev=12,flicker=False,h=.013,trust=.85):
    t=stock==1
    table,cen=z
    weights=probs(w,cen[1:,3:]if t else cen[1:,:3],ev=ev,flicker=flicker,h=h,trust=trust)
    conf=weights[:,None]*table[:,:,10+int(t)]
    layer=(conf[:,:,None]*table[:,:,slices[stock]]).sum(0)
    return sample(layer,raw)+old*(1-sample(conf.sum(0)[:,None],raw)/raw.max(1,keepdims=True))
def data(indices=dev,charts=False):
    chips=chart() if charts else surfaces()[1]
    for idx,S0 in zip(indices,ssfs(indices)):
        fields=standard(S0)
        for t in (False,True):
            weights,mat,wb,ccm=transform(S0,fields,t,False)
            for i,(k,name,L)in enumerate(sources):
                u=estimate_white(wb,ccm,L@weights,t)
                ev=6 if k>=2 else 12
                raw=chips@(L[:,None]*weights)
                rgb=raw@mat.T
                receptor=raw*wb[[0,1,3]]
                light=L@weights*wb[[0,1,3]]
                w=light/light.sum()
                _,y=measure(t,chips,[L])
                for stock in ([1]if t else [0,2,3]):
                    trg=y if t else y[:,slices[stock]]
                    old=cpp.condition(stock,rgb,ev,u,k>=2)[0][:,:trg.shape[1]]
                    yield idx,stock,k,trg,receptor,old,w,ev
def metrics(e):return np.sqrt(np.mean(e**2))
def get(a):
    with np.load(cache/(a+'.npz'))as z:
        return z['table'],z['center']
def run():
    z=get('cohort')
    rng=np.random.default_rng(1888)
    from collections import defaultdict
    acc=defaultdict(list)
    for idx,k,l,truth,raw,old,w,ev in data():
        pos=w+rng.normal(0,.010,3);pos/=pos.sum()
        candidates=[old,response(z,k,raw,old),response(z,k,raw,old,w,ev,l>=2),
                    response(z,k,raw,old,pos,ev,l>=2),response(z,k,raw,old,w,ev,l>=2,.008,.97),
                    response(z,k,raw,old,pos,ev,l>=2,.008,.97)]
        e=np.log2(np.maximum(np.asarray(candidates),1e-10)/truth)
        acc[k,l].append(e)
    print('2.4 no-white measured perturbed higher-trust higher-trust-perturbed')
    for (k,l),v in sorted(acc.items()):
        print(names[k],l,np.sqrt(np.mean(np.array(v)**2,axis=(0,2,3))).round(4))
if __name__=='__main__':run()
