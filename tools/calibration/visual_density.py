"""48 µm aperture after physical development and before scanner/display.
K-14 uses the E-88 3200 K viewing illuminant, a photopic visual approximation.
HIE uses its neutral silver transmittance with F-13 base + fog restored.
"""
from led import before,get
from probe import Model
from grain_stats import aperture
import os,numpy as np,cv2 as cv,colour
from scipy.optimize import brentq
from pathlib import Path
def photopic(cpp):
    data=np.array([[float(k.strip().rstrip('f')) for k in line.strip().strip('{},').split(',')] for line in (cpp/'kr_bands.inc').read_text().splitlines() if '{' in line])
    nm=np.arange(400.,701.,5)
    Y=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(colour.SpectralShape(400,700,5)).values[:,1]
    w=Y/(nm**5*np.expm1(1.438777e7/(3200*nm)))
    return data[:,:3].astype('f'),np.float32(w/w.sum())
def test(name,stock):
    os.environ.update(FIXGAIN='1',PH_LEDW='0')
    cpp=before if name=='base' else Path('app/src/main/cpp')
    model=Model(name+'-negative')
    fog=get(cpp,'irD')[0,0]
    dyes,w=photopic(cpp)
    def negative(level,n,grain):
        scene=np.full((128 if n>200 else 16,n,3),level,'f')
        v=model.render(stock,scene,grain=grain,halation=0,sd=0)
        if stock==2:return v[:,:,0]*10**(-fog)
        def integrate(q):
            return np.exp(q@(-np.log(10)*dyes.T).astype('f'))@w
        return np.concatenate([integrate(q)for q in np.array_split(v,16)])
    level=brentq(lambda l:np.log10(negative(l,48,0).mean())+1,.01,2)
    out=[]
    for n in (2048,3456,4096,6144):
        trans=negative(level,n,1)
        D=-np.log10(cv.filter2D(trans,-1,aperture(.024*n/36))[16:-16,20:-20].astype(float))
        print(name,stock,n,'level %.5f D %.6f stdev %.6f ref %.5f'%(level,D.mean(),D.std(),.018 if stock==2 else .010),flush=True)
        out.append([stock,n,D.mean(),D.std()])
    return out
if __name__=='__main__':
    for key in ['base','new']:
        a=np.vstack([test(key,stock) for stock in (2,3)])
        np.savetxt('.lab/work/visual-'+key+'.csv',a,delimiter=',',header='stock,width,D,sigma')
