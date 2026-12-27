"""Compare the red fringe for sources of comparable *observed* core radius.
The samples are not paired, so treat the residuals as a constraint, not
evidence of a unique thickness, return ratio, material constant or process.
"""
from lamp_render import *
from itertools import product
def select(r):
    return neutral(r) and r[5]>.07 and np.isfinite(r[7])
def rows(a):
    return np.array([[r[3],r[5],r[6],r[7],r[8]]for r in a if select(r)])
def med(z):
    return np.array([np.median(z[(z[:,0]>=x)&(z[:,0]<y),1:],0) for x,y in [(0,.08),(.08,.126),(.126,.19)]])
def run():
    observed=rows(measured())
    target=med(observed)
    print('target',target.round(4),flush=True)
    print('base',med(rows(simulate('base'))).round(4),flush=True)
    candidates=[]
    for near,sigma,lobe,(red,green) in product([.35,.55,.72],[.045,.065,.09],[3.5,6],[(.10,.036),(.09,.040),(.12,.050)]):
        for k,v in zip(['NEAR','SIGMA','LOBE','R','G'],[near,sigma,lobe,red,green]):
            os.environ['T_'+k]=str(v)
        a=rows(simulate('new',w=2160))
        fit=med(a)
        err=np.sqrt((((fit-target)/[.15,.07,.11,.11])**2).mean())
        candidates.append([err,near,sigma,lobe,red,green,len(a),*np.nanmedian(a[:,1:],axis=0)])
        print(' '.join('%6.4f'%x for x in candidates[-1]),flush=True)
    print('best',np.round(sorted(candidates)[:5],5),flush=True)
if __name__=='__main__':run()

def robust_fit():
    # Test uncertainty in core intensity, capture scale and background.
    # Give the observed radius bins weights proportional to their counts.
    obs=rows(measured())
    target=med(obs)
    wt=np.histogram(obs[:,0],[0,.08,.126,.19])[0]
    wt=wt/wt.sum()
    print('weighted bins',wt,'target',target.round(4),flush=True)
    scenarios=[(2160,(1,1,1),.005),(2580,(1,.95,.83),.0015),(2380,(.91,1,1.12),.013)]
    a0=[]
    for near,sigma,lobe,(red,green) in product([.34,.52,.70],[.035,.047,.064],[3.5,6],[(.09,.040),(.083,.047),(.075,.046),(.066,.044),(.11,.062)]):
        for k,v in zip(['NEAR','SIGMA','LOBE','R','G'],[near,sigma,lobe,red,green]):
            os.environ['T_'+k]=str(v)
        scores=[]; summary=[]
        for w,c,bg in scenarios:
            a=rows(simulate('new',w=w,white=c,background=bg))
            v=med(a)
            # Weight by robust variation in measurements. Include the
            # unconditional median so large saturated sources do not dominate.
            residual=(v-target)/[.17,.10,.14,.10]
            m=np.median(a[:,1:],0)
            diff=(m-np.median(obs[:,1:],0))/[.17,.10,.14,.10]
            ss=.55*(wt@np.mean(residual**2,1))+.45*np.mean(diff**2)
            scores.append(np.sqrt(ss) if np.isfinite(ss) else 2)
            summary.extend([len(a),*m])
        a0.append([np.mean(scores),near,sigma,lobe,red,green,*scores,*summary])
        print(' '.join('%.5f'%x for x in a0[-1]),flush=True)
    np.savetxt(work/'halo-grid.csv',sorted(a0),delimiter=',',fmt='%.6f')
