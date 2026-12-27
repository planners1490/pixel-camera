"""Estimate scanning + grain edge spread with the cross spectrum of disjoint
CFA subgrids. The result is an upper bound on scanner blur if actual grain
clouds have nonzero size. No paired test data used in this fit.
"""
from grain_stats import cfa,work,ppm
import numpy as np
from scipy.optimize import least_squares
def spectrum(n,c):
    # The 64x64 regions and their activity are fixed in grain_stats.py.
    data=np.load(work/f'grains-{n}-{c}.npy')
    ids=np.argsort(data[:,1])[:240] if n else np.arange(0,len(data),4)
    a,b=cfa(n,c)
    f=np.fft.fftfreq(64)
    r=np.hypot(f[:,None],f[None,:])*ppm
    hann=np.hanning(64)
    window=hann[:,None]*hann[None,:]
    def spec(v,dy,dx):
        v=v[190:-190,190:-190]
        h,w=np.array(v.shape)//64
        tiles=v[:64*h,:64*w].reshape(h,64,w,64).transpose(0,2,1,3).reshape(-1,64,64)[ids]
        tiles=tiles/np.maximum(tiles.mean((1,2))[:,None,None],1)-1
        phase=np.exp(-2j*np.pi*(dy*f[:,None]+dx*f[None,:]))
        return np.fft.fft2(tiles*window)*phase
    x=spec(*a[0]);y=np.mean([spec(*z)for z in b],0)
    cross=np.real(x*np.conj(y))
    freq=np.arange(7,41,2)
    powers=np.stack([np.mean(cross[:,abs(r-f)<1],1)for f in freq],1)
    # Avoid the low frequency residual texture of the photographed scene,
    # and high frequencies where the two subgrids alias differently.
    select=(freq>=11)&(freq<=35)
    def fit(ps):
        x=freq[select];s=ps[select]
        s=s/np.mean(s[:3])
        def residual(q):return q[0]*np.exp(-(2*np.pi*x*.001*q[1])**2)-s
        return least_squares(residual,[1.3,6],bounds=([.1,0],[8,25]),loss='soft_l1',f_scale=.05).x[1]
    rng=np.random.default_rng(32728)
    widths=[fit(powers[rng.choice(len(powers),len(powers))].mean(0))for _ in range(120)]
    return np.percentile(widths,[5,50,95]),powers.mean(0)
def fit_edges(n,c):
    a=np.loadtxt(work/f'edges{n}.csv',delimiter=',')
    sel=(a[:,2]==c)&(a[:,6]<12)
    u,v=a[sel,5:7].T
    d=u*u-v*v
    return np.sign(d)*np.sqrt(abs(d))
def main():
    result=[]
    for c in (0,1,2):
        for n in (0,13,17):
            est,p=spectrum(n,c)
            ret=[n,c,*est]
            print('frame',n,'channel',c,'effective cloud sigma (um)',est.round(3),end=' ')
            if n:
                e=fit_edges(n,c)
                q=np.percentile(e,[10,25,50])
                residual=np.sqrt(np.maximum(0,q**2-est[1]**2))
                print('sharp pairs',len(e),'p10/25/50',q.round(2),'after upper bound',residual.round(2),flush=True)
                ret.extend([len(e),*q,*residual])
            else:
                print(flush=True)
                ret.extend([np.nan]*7)
            result.append(ret)
    np.savetxt(work/'combined-blur.csv',result,delimiter=',',fmt='%.5f',header='scene,c,cloud05,cloud50,cloud95,n,d10,d25,d50,r10,r25,r50')
def estimate():
    """Conservative approximation of additional emulsion spread.
    Remove the full measured grain + scanner cloud, then split the residual
    variance equally between unmodelled capture effects and development.
    This attribution is an assumption, not identifiable from these data.
    """
    rows=np.loadtxt(work/'combined-blur.csv',delimiter=',')
    for c in range(3):
        all_edges=[]
        for n in (13,17):
            e=fit_edges(n,c)
            u=rows[(rows[:,0]==n)&(rows[:,1]==c),3][0]
            all_edges.extend(e*abs(e)-u*u)
        r=np.sqrt(max(0,np.percentile(all_edges,10)))
        print('channel',c,'pairs',len(all_edges),'p10 um',round(r,2),'assigned um',round(r/np.sqrt(2),2))
if __name__=='__main__':
    main()
    estimate()
