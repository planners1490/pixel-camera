"""Development experiments only, on the even half of the prior held-out split."""
from infrared import *
def bilateral(delta,Y,lut,sigma=.82,ry=.58,rl=.52,r=2):
    # Approximate bilateral denominator has nonzero weights for clipped/flat regions.
    logY=np.log2(np.maximum(Y,.002))
    X=np.zeros_like(delta)
    W=np.zeros_like(delta)
    t=np.pad(np.stack([delta,logY,lut]),((0,0),(r,r),(r,r)),mode='edge')
    h,w=Y.shape
    for i in range(-r,r+1):
        for j in range(-r,r+1):
            e,y,l=t[:,r+i:r+h+i,r+j:r+w+j]
            weight=np.exp(-.5*(i*i+j*j)/sigma**2)/(1+((y-logY)/ry)**2+((l-lut)/rl)**2)
            X+=e*weight
            W+=weight
    return X/W
def analyse():
    results={}
    for k in range(4,len(files),10):
        path=work/f'{k}.npz'
        if not path.exists():continue
        t=dict(np.load(path))
        lut,net,flip,rot,Y,d,m=[t[x]for x in ['lookup','pred','flip','rot','Y','truth','m']]
        _,rgb,_,_,_=inputpair(k)
        gray=(np.ptp(rgb,axis=2)<.12*rgb.max(2))&(Y>.05)&(Y<.7)
        gray&=rgb.max(2)<.936
        edge=abs(Y-cv.blur(Y,(3,3)))>.08*Y
        def score(name,x):
            err=x-d
            val=err[m]
            results.setdefault(name,[]).append([np.mean(val**2),np.mean(abs(val)),np.mean((val-np.median(val))**2),np.mean(err[m&edge]**2)])
        score('base',lut+.8*smooth(net-lut,3))
        for name,p in [('one',net),('tta',(net+flip+rot)/3)]:
            score(name+'-net',p)
            base=p-lut
            smoothmap=bilateral(base,Y,lut)
            for op,b in [('raw',base),('bil',smoothmap),('bil2',bilateral(base,Y,lut,1.55,.37,.4))]:
                for weight in [.75,.86,.94,1.]:
                    r=lut+b*weight
                    label=f'{name}-{op}-{weight}'
                    score(label,r)
                    if op=='bil':
                        for a in [.5,1.]:
                            score(label+f'-gray{a}',r-a*np.median(r[gray]))
                        for a in [.86,.94,1.07]:
                            score(label+f'-s{a}',r*a)
    for key,z in sorted(results.items(),key=lambda p:np.mean(p[1],axis=0)[0]):
        a,b,c,e=np.mean(z,axis=0)
        print(key,len(z),*np.round([np.sqrt(a),b,np.sqrt(c),np.sqrt(e)],5))
if __name__=='__main__':analyse()
