from dev import *
from collections import defaultdict
import sys
def assess(d,charts=False):
    rng=np.random.default_rng(90037)
    all={name:get(name) for name in d}
    acc=defaultdict(list)
    for idx,k,l,truth,raw,old,w,ev in data(charts=charts):
        pos=w+rng.normal(0,.011,3);pos/=pos.sum()
        c=[old]
        for z in all.values():
            for wt in [w,pos,None]:
                c.append(response(z,k,raw,old,wt,ev,l>=2,.010,.92))
        e=np.log2(np.maximum(np.asarray(c),1e-10)/truth)
        acc[k,l>=2].append(e)
    print('dev',charts,d,'2.4, each: measured, perturbed,missing')
    for (k,l),v in sorted(acc.items()):
        print(names[k],l,np.sqrt(np.mean(np.array(v)**2,axis=(0,2,3))).round(4))
if __name__=='__main__':
    for c in (False,True):assess(sys.argv[1:]or ['cohort','narrow','wide'],c)

