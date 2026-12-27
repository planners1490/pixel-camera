"""Compare photographed negatives with full C++ exposures and dye clouds.
Never align using a simulated image. No display transform enters these scores.
"""
from led import *
import cv2 as cv, sys
from itertools import product
def metrics(y,p):
    e=p-y
    return np.array([np.mean(abs(e)),np.mean(e**2)**.5,np.percentile(abs(e),90),
                     np.mean(abs(e-e.mean(1,keepdims=True))),*np.mean(e,0)])
def scanner(led,amounts):
    # Vectorised optical integration in chunks to avoid a 1+ GB temporary.
    signals=led.signals.astype('f')
    dyes=(-led.dye.T*np.log(10.)).astype('f')
    def block(a):
        b=a.reshape(-1,3)
        m=np.exp(b@dyes)@signals
        return -np.log10(m.reshape(a.shape))
    return np.concatenate([block(a)for a in np.array_split(amounts,60)])
def measure(n,version,retain=False):
    cpp=before if version=='base' else Path('app/src/main/cpp')
    led=Led(cpp)
    vals=np.load(work/f'tiles{n}.npy')
    scene=np.load(work/f'paired{n}.npz')['rgb']
    x,y=vals[:,:2].T.astype(int)
    ij=np.arange(-8,9)
    # cv.blur used BORDER_REFLECT_101 in register.py at the last partial row.
    def reflect(j,N):return np.minimum(abs(j),2*N-2-abs(j))
    roi=(reflect(y[:,None,None]+ij[None,:,None],scene.shape[0]),
         reflect(x[:,None,None]+ij[None,None,:],scene.shape[1]))
    truth=vals[:,5:]
    exposed=Model(version+'-exposed').render(0,scene,grain=0,sd=0)
    xx=exposed[roi].mean((1,2)).astype(float)
    scalar=led.score(xx,truth)['ev']
    print(n,version,'regions',len(truth),'alignment',scalar,flush=True)
    neg=Model(version+'-negative')
    rec={'tiles':len(truth),'delta_EV':float(scalar)}
    for ev in (0,scalar):
        amount=neg.render(0,scene,ev=ev,grain=0,sd=0)
        # The digitized reference image is averaged in D on 17x17 cells.
        pred=scanner(led,amount[roi]).mean((1,2))
        label='aligned'if ev else 'direct'
        stats=metrics(truth,pred)
        print('full',label,np.round(stats,6),flush=True)
        rec[label]=stats.tolist()
        if ev and retain:
            np.savez(work/f'scores-{n}-{version}.npz',truth=truth,pred=pred,D=scanner(led,amount),xy=vals[:,:2])
    sensitivity=[]
    for shift in product([-5,0,5],repeat=3):
        l=Led(cpp,shift)
        z=l.score(xx,truth)
        sensitivity.append([*shift,z['ev'],*z['aligned']])
    for sc in (Led(cpp,profile=True),Led(cpp,spread=.75),Led(cpp,spread=1.25)):
        print('aux',sc.score(xx,truth)['aligned'][:4])
    a=np.array(sensitivity)
    print('27 LED scenarios (mean log-exposure approximation)',np.round(np.percentile(a[:,4],[0,50,100]),6),flush=True)
    rec['sensitivity']=a.tolist()
    return rec
if __name__=='__main__':
    for arg in (sys.argv[1:] or ['13','17']):
        n=int(arg)
        results={k:measure(n,k,True)for k in ('base','new')}
        a,b=[np.array(q['sensitivity'])for q in results.values()]
        print(n,'robust wins',np.sum(b[:,4]<a[:,4]),'of',len(a),flush=True)
        (work/f'gold{n}.json').write_text(json.dumps(results,indent=1))
