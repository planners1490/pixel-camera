"""Bridge the NIR passbands with USGS splib07a reflectance measurements.
All sensor passbands here are explicitly proxies, not camera measurements.
"""
from pathlib import Path
from zipfile import ZipFile
from spectra import weights, sunlight, nm, observer
from scipy.optimize import minimize_scalar
import numpy as np, re, sys
w=np.arange(380,1001,5)
path=Path('.lab/data/ASCIIdata_splib07a.zip')
def read(final=False):
    z=ZipFile(path)
    def arr(name):
        return np.fromstring(z.read(name).split(b'\n',1)[1],sep=' ')
    waves={k:1000*arr(next(x for x in z.namelist()if 'Wavelengths_'+k+'_' in x))for k in ('ASD','BECK')}
    for group in ['V','A','L','S','C']:
        names=sorted(f for f in z.namelist() if '/Chapter'+group+'_' in f and f.endswith('_AREF.txt')and ('_ASD'in f or '_BECK'in f))
        samples=[]
        for i,f in enumerate(names):
            if (i%5==4)!=final:continue
            grid=waves['ASD' if '_ASD'in f else 'BECK']
            value=arr(f)
            assert len(grid)==len(value)
            ok=(value>=0)&(value<1.4)&(grid>=360)&(grid<=1030)
            if ok.sum()<35 or grid[ok].min()>405 or grid[ok].max()<990:continue
            if np.diff(grid[ok]).max()>25:continue
            spectrum=np.interp(w,grid[ok],value[ok])
            if np.min(spectrum[8:])<.001:continue
            samples.append(spectrum)
        if samples:yield group,np.array(samples)
def lamp():
    tail=lambda t:1/(t**5*np.expm1(1.438777e7/(6504*t)))
    return np.interp(w,nm,sunlight)*tail(np.maximum(w,780.))/tail(780.)
def bands():
    d=lamp()
    v,ir=np.pad(weights[:,10:12],((0,len(w)-len(weights)),(0,0))).T*d
    share=ir.sum()/(ir.sum()+v.sum())
    # RG830 transmission anchors from SCHOTT. Detector response is unknown:
    # contrast a broad rectangular NIR band with two plausible Si tails.
    rg=np.interp(w,[740,780,790,800,810,820,830,840,850,860,890,950],[0,.001,.007,.030,.099,.260,.490,.699,.837,.919,.985,.99])
    scenarios=[(w>=750)*(w<=900)*d, rg*d*np.clip((1010-w)/200,0,1), (w>=750)*d*np.clip((980-w)/160,0,1)]
    return share,v/v.sum(),ir/ir.sum(),[x/x.sum()for x in scenarios]
def compute(s):
    share,v,ir,proxies=bands()
    red=s@v
    target=s@ir
    y=s[:,:len(nm)]@(sunlight*(observer@np.array([.2627,.678,.0593])))
    y/=sunlight@(observer@np.array([.2627,.678,.0593]))
    return red,target,y,[s@p for p in proxies]
def error(s,coef):
    share=bands()[0]
    red,real,y,proxies=compute(s)
    full=(1-share)*red+share*real
    e=[]
    for proxy in proxies:
        q=(1-share)*red+share*((1-coef)*proxy+coef*red)
        e.append(np.log2(q/full))
    return np.array(e)
def report(group,s,coef):
    print(group,len(s),'IR/Y median',round(np.median(np.log2(compute(s)[1]/compute(s)[2])),3),
          'base,new RMS',*[np.sqrt(np.mean(error(s,c)**2,axis=1)).round(4) for c in (0,coef)])
if __name__=='__main__':
    final=len(sys.argv)>1 and sys.argv[1]=='final'
    samples=list(read(final))
    all_s=np.vstack([s for g,s in samples])
    print('D65 share',bands()[0])
    if not final:
        opt=minimize_scalar(lambda a:np.mean(abs(error(all_s,a))),bounds=(0,.3),method='bounded')
        print('MAE best',opt.x)
        for k in range(3):
            opt=minimize_scalar(lambda a:np.mean(error(all_s,a)[k]**2),bounds=(0,.3),method='bounded')
            print(k,'best',opt.x)
    coef=float(sys.argv[2])if len(sys.argv)>2 else .06
    for group,s in samples+[('all',all_s)]:report(group,s,coef)
