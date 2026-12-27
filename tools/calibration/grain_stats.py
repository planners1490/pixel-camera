"""Estimate Gold granularity from disjoint CFA photosites under each LED.
Photon/read noise mostly decorrelates. Compression, illumination leakage,
scanner optics and residual scene texture remain in this effective estimate.
"""
import numpy as np,cv2 as cv, rawpy
from gold import root,work,channels
cv.setNumThreads(3)
ppm=3360/36.
def aperture(radius,dy=0,dx=0):
    r=int(np.ceil(radius+1))
    y,x=np.ogrid[-r:r+1,-r:r+1]
    h=np.zeros((2*r+1,)*2)
    q=(np.arange(20)+.5)/20-.5
    for a in q:
        for b in q:h+=((x+a+dx)**2+(y+b+dy)**2)<radius**2
    return (h/h.sum()).astype('f')
def block(a,t=64):
    h,w=a.shape
    return a[:h//t*t,:w//t*t].reshape(h//t,t,w//t,t).mean(axis=(1,3)).ravel()
def cfa(n,c):
    if n:fn=next(root.glob(f'film-scans/frame{n}/*-{channels[c]}-*.ARW'))
    else:fn=next(root.glob(f'clear-base/*-{channels[c]}-*.ARW'))
    with rawpy.imread(str(fn)) as r:
        a=r.raw_image_visible.astype('f')-r.black_level_per_channel[0]
    # Use the green pair as separate measurements for green LED.
    if c==1:return [(a[::2,1::2],0,0)],[(a[1::2,::2],.5,-.5)]
    p=c//2
    return [(a[p::2,p::2],0,0)],[(a[::2,1::2],-.5*p,.5*(1-p)),(a[1::2,::2],.5*(1-p),-.5*p)]
def get(n,c):
    a,b=cfa(n,c)
    # Background varies slowly, relative density is read from the flat field.
    if n:
        den=np.load(work/f'scan{n}_{c}.npy')
        base=np.median(np.r_[den[150:-150,12:44].ravel(),den[150:-150,-36:-10].ravel(),den[10:27,300:-300].ravel()])
        D=-np.log10(np.maximum(den/base,.001))
    else:D=np.zeros_like(a[0][0])
    rect=np.s_[190:-190,190:-190]
    low=cv.GaussianBlur(D,(0,0),4)[rect]
    t=block(low)
    activity=np.sqrt(np.maximum(block(low**2)-t**2,0))
    vals=[t,activity]
    for diam in [24,48,96]:
        def measure(z):
            l=np.mean([cv.filter2D(v,-1,aperture(.0005*ppm*diam,di,dj))for v,di,dj in z],axis=0)
            d=np.log10(np.maximum(l,.5))
            return (d-cv.GaussianBlur(d,(0,0),7))[rect]
        q=measure(a); p=measure(b)
        vals.extend([block(q*p),block(q*q),block(p*p)])
    res=np.stack(vals,axis=1)
    return res
def describe(z):
    s=np.sign(z)*np.sqrt(np.abs(z))
    print('n=',len(z),'median D & texture',np.round(np.median(z[:,:2],0),4),'cross sigma 24,48,96um',np.round(np.median(s[:,2::3],0),5),'primary 48um',round(np.median(s[:,6]),5))
if __name__=='__main__':
    for c in range(3):
        samples=[]
        for n in (0,13,17):
            path=work/f'grains-{n}-{c}.npy'
            if not path.exists():np.save(path,get(n,c))
            a=np.load(path)
            print(c,n,'lowest texture',end=' ')
            describe(a[a[:,1].argsort()[:65]] if n else a)
            if n:samples.append(a)
        z=np.vstack(samples)
        for start in np.arange(0,1.3,.2):
            y=z[(z[:,0]>start)&(z[:,0]<start+.2)]
            if len(y)>30:describe(y[y[:,1].argsort()[:min(70,1+len(y)//5)]])

def layer_cov(n):
    """Upper bound on interlayer correlation, independent of the digital image."""
    ds=[]
    for k in range(3):
        raw=np.load(work/f'scan{n}_{k}.npy')
        base=np.median(np.r_[raw[150:-150,12:44].ravel(),raw[150:-150,-36:-10].ravel(),raw[10:27,300:-300].ravel()])
        ds.append(-np.log10(np.maximum(raw/base,.001)))
    for k in (0,2):
        # Fractional Fourier phase correction, preserving AC amplitude.
        reg=np.s_[200:-200,200:-200]
        edge=lambda d: (cv.GaussianBlur(d,(0,0),1.5)-cv.GaussianBlur(d,(0,0),4))[reg]
        (dx,dy),s=cv.phaseCorrelate(edge(ds[1]),edge(ds[k]))
        print('LED shift',n,k,dx,dy,s)
        h,w=raw.shape
        assert np.hypot(dx,dy)<9
        freq=np.fft.fftfreq(h)[:,None]*dy+np.fft.rfftfreq(w)[None,:]*dx
        ds[k]=np.fft.irfft2(np.fft.rfft2(ds[k])*np.exp(2j*np.pi*freq),s=(h,w)).astype('f')
    hp=[];sig=[];activity=[];cross=[];density=[]
    for c,d in enumerate(ds):
        a=cv.filter2D(d,-1,aperture(ppm*.024))
        low=cv.GaussianBlur(d,(0,0),6)
        q=(a-low)[reg]
        density.append(block(low[reg]))
        activity.append(np.sqrt(np.maximum(block(low[reg]**2)-block(low[reg])**2,0)))
        hp.append(q)
        sig.append(block(q*q))
    for i,j in [(0,1),(0,2),(1,2)]:cross.append(block(hp[i]*hp[j]))
    z=np.array([*density,*activity,*sig,*cross]).T
    np.save(work/f'cov{n}.npy',z)
    return z
