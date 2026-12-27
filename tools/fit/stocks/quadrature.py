"""Fold continuous spectral traces into linear 5 nm radiance samples.
Input order: Gold E-7022, 5219, HIE F-13, KR E-88, Wratten 2 #25 PDFs.

Point sampling a trace truncated at a labelled wavelength mishandles a PDF
endpoint rounded a few thousandths of a nanometre above/below a grid point.
Integrate the recorded log sensitivities *after* conversion to linear response.
Do not invent UV/IR responses beyond the available wavebands.
"""
from pathlib import Path
import sys,pymupdf,numpy as np
from wratten import trace
base=Path(__file__).parent

def vector(page,ids,x0,scale,origin,y0,yscale):
    draws=page.get_drawings()
    points=[]
    for i in ids:
        for kind,*p in draws[i]['items']:
            if kind=='l':points.extend(map(tuple,p))
            elif kind=='c':
                t=np.linspace(0,1,91)
                b=np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]
                points.extend(map(tuple,b@np.asarray(p)))
            else:raise ValueError(kind)
    x,y=np.array(sorted(points)).T
    nm=origin+(x-x0)/scale
    log_s=(y0-y)/yscale
    def sens(w):return 10**np.interp(w,nm,log_s,left=-100,right=-100)
    return sens

def fold(fun,step,low,high):
    # Midpoint quadrature of the hat basis on the measured wavelength grid.
    wavelength=np.arange(low+step*.5,high,step)
    y=fun(wavelength)*step/5
    t=(wavelength-low)/5
    i=np.floor(t).astype(int)
    n=1+(high-low)//5
    return np.bincount(i,weights=y*(1-t+i),minlength=n)+np.bincount(i+1,weights=y*(t-i),minlength=n)

def measured(paths):
    gold,tung,ir,kr=[pymupdf.open(f)for f in paths[:4]]
    # Graph frame and tick spacings, PDF points. The KR publication has
    # slightly non-uniform x ticks. Follow its 300..700 nm grid.
    neg=[vector(gold[3],i,74.871,.401052,250,498.775,37.87825)
         for i in (range(99,128),range(77,99),range(63,77))]
    neg+=[vector(tung[3],[i],352.654,.400988,250,669.794,37.8645)for i in (112,111,110)]
    slide=[vector(kr[3],[i],74.651,.40192,250,474.77,37.87) for i in (18,17,16)]
    irA,irB=[vector(ir[6],[i],73.533,.25062875,200,188.15,30.265) for i in (40,41)]
    x,d=trace(paths[4])
    def through(w):
        # The D=3 floor hides the blue-green transmission; assume none.
        return (w>=x.min())*10**(-np.interp(w,x,d))*np.sqrt(irA(w)*irB(w))
    return neg+slide+[lambda w:through(w)*(w<700),lambda w:through(w)*(w>=700)]

def build(paths):
    funcs=measured(paths)
    def integrate(step):
        return np.stack([fold(fn,step,380,935) if i>=9 else
                         np.pad(fold(fn,step,380,780),(0,31))for i,fn in enumerate(funcs)],1)
    values=integrate(.01)
    coarse=integrate(.05)
    diff=abs(values/values.sum(0)-coarse/coarse.sum(0)).sum(0)
    print('L1 relative change per band, 0.05 to 0.01 nm quadrature',diff)
    assert np.max(diff)<.00075 and np.min(values)>=0
    values[values<1e-18]=0
    np.savetxt(base/'integration.csv',np.c_[np.arange(380,936,5),values],delimiter=',',fmt='%.11g',
        header='nm,Gold_RGB,5219_RGB,K64_RGB,HIE_visible_through_25,HIE_IR_through_25 (linear radiance weights)')
if __name__=='__main__':build(sys.argv[1:])
