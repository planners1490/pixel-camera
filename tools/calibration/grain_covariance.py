"""Inversely estimate effective relative grain covariance. Treat each scene
as one observation. The scanned positive includes scanner grain suppression,
so constrain and shrink. Keep Status M 48 um amplitudes fixed.
"""
from grain800 import *
from scipy.optimize import least_squares
from led import get
sys.path.insert(0,'tools/fit/stocks')
from densitometry import M

def profile():
    f=np.arange(9,48,6)
    v=np.loadtxt(cache/'scans-noise.csv',delimiter=',')
    refs=[]
    for n in sorted(set(v[:,0])):
        a=v[v[:,0]==n]
        # Equal-area ring normalized spectral power per spatial frequency.
        beta=np.polyfit(f*f,np.log((a[:,13:20]**2/f).T),1)[0]
        sd=1.e3*np.sqrt(np.maximum(-beta,0))/(2*np.pi)
        print('TIFF',int(n),'tiles',len(a),'sigma µm',np.percentile(sd,[25,50,75]).round(2),'corr',np.median(a[:,9:12],0).round(2))
        if len(a)>=32:refs.append(np.r_[np.median(sd),np.median(a[:,9:12],0)])
    m=np.median(refs,0)
    # 5 µm RA-4 PSF and an integrated square aperture with a variance
    # pitch^2/12. Constrain to a nonzero dye radius despite scan sharpening.
    print('reference median',m.round(5),'deduct 5µm + pixel',np.sqrt(max(0,m[0]**2-25-(36000/5456)**2/12)))
    return m[1:]
def calibration():
    v=Path('app/src/main/cpp')
    amounts=get(v,'cs41Amount')
    dye=get(v,'cs41Bands')[:,:3]
    base=get(v,'cs41Base')[:,0]
    gr=np.loadtxt('tools/fit/stocks/granularity.csv',delimiter=',')
    cs=np.loadtxt('tools/fit/stocks/cs800.csv',delimiter=',')
    slope=lambda a:np.polyfit(cs[48:81,0]*np.log10(2),a[48:81],1)[0]
    scale=slope(cs[:,1:4])/slope(cs[:,4:7])
    model=Model('new')
    def encode_d(a):
        x=np.maximum(a,1.e-6)
        return np.where(x<.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    def response(ev):
        return encode_d(model.cs41_print(ev)@p3to709.T)
    J=[];P=[];V=[]
    for k in range(48,81,4):
        A=M*10**(-(base+dye@amounts[k])[:,None])
        J.append((A/A.sum(0)).T@dye)
        a,b=k-1,k+1
        x=(k-64)/8
        h=np.eye(3)/8
        P.append(((response(x+h)-response(x-h)).astype(float)/(amounts[b]-amounts[a])[:,None]).T)
        V.append(gr[k,1:]*scale)
    return np.array(J),np.array(P),np.array(V)

def solve():
    target=profile()
    J,P,v=calibration()
    def project(p):
        C=np.outer(p,p);np.fill_diagonal(C,1)
        rms=lambda m:np.sqrt(np.diagonal(m@C@m.transpose(0,2,1),axis1=1,axis2=2))
        g=v.copy()
        for _ in range(22):g*=v/rms(J*g[:,None,:])
        m=P*g[:,None,:]
        transfer=m/rms(m)[:,:,None]
        out=transfer@C@transfer.transpose(0,2,1)
        return out[:,[0,0,1],[1,2,2]]
    for w in [0,.25,.5,1]:
        resid=lambda p:np.r_[(project(p)-target).ravel()/3,(p-.8)*w]
        p=least_squares(resid,[.8]*3,bounds=(.25,.995)).x
        print('prior',w,'shared',p.round(4),'positive corr',np.median(project(p),0).round(3))
    for p in [[.8]*3,[.96]*3,[.96,.98,.88]]:
        print('check',p,np.median(project(p),0).round(3))
if __name__=='__main__':solve()

def amplitudes():
    # Effective channel balance using five frame-level ratios with at least
    # 32 flat tiles. Keep green (photopic anchor) at the 5219-based prior.
    v=np.loadtxt(cache/'scans-noise.csv',delimiter=',')
    ref=[]
    for n in sorted(set(v[:,0])):
        a=v[v[:,0]==n]
        if len(a)>=32:ref.append(np.median(a[:,[6,8]]/a[:,7:8],0))
    targets=np.asarray(ref)
    J,P,v=calibration()
    common=np.array([.97,.8,.93])
    C=np.outer(common,common);np.fill_diagonal(C,1.)
    def pred(q):
        target=v*np.exp([q[0],0,q[1]])
        rms=lambda m:np.sqrt(np.diagonal(m@C@m.transpose(0,2,1),axis1=1,axis2=2))
        g=target.copy()
        for i in range(24):g*=target/rms(J*g[:,None,:])
        amp=rms(P*g[:,None,:])
        return np.median(amp[:,[0,2]]/amp[:,1:2],0)
    def fit(y):
        # The relative channel gains are regularized in log units.
        # Equal weight to the analog prior and the positive-scan residual.
        return least_squares(lambda q:np.r_[np.log(pred(q)/y).ravel()/np.sqrt(len(y)),q],
                            np.zeros(2),loss='soft_l1',f_scale=.35).x
    print('prior amplitude',pred([0,0]),'scanned ratios R/G, B/G',np.median(targets,0))
    for i,t in enumerate(targets):
        z=fit(np.delete(targets,i,0))
        print('omit frame',i,'scale',np.exp(z).round(4),'target',t.round(4),'RMS log ratio prior, fitted',
              np.round([np.mean(np.log(pred(p)/t)**2)**.5 for p in [[0,0],z]],5))
    q=fit(targets)
    print('all scale',np.exp(q),'amplitude',pred(q))
