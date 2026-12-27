"""Vector readout of Kodak E-88 (June 2009), p4. All coordinates in PDF pt."""
from pathlib import Path
import numpy as np
import pymupdf,sys
from scipy.optimize import least_squares

def path(d,i):
    out=[]
    for kind,*pts in d[i]['items']:
        if kind=='l':out.extend(pts)
        elif kind=='c':
            t=np.linspace(0,1,101)
            out.extend(np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]@np.array(pts))
        else:raise ValueError(kind)
    p=np.asarray(out)
    return p[p[:,0].argsort()].T
def fit_mtf(f,y):
    def error(p):
        w,s,b,t,r=p
        gauss=lambda sigma:np.exp(-2*(np.pi*.001*f*sigma)**2)
        return (w*gauss(s)+(1-w)*gauss(b))*(1+t*(1-gauss(r)))-y
    prev=[.50551,3.9972,8.9156,.32179,48.426]
    p=least_squares(error,prev,bounds=([0,1,5,0,5],[1,9,30,.5,100])).x
    for a in [prev,p]:
        e=error(a)
        print('MTF',a,np.sqrt(np.mean(e**2)),np.max(abs(e)))
def extract(pdf):
    d=pymupdf.open(pdf)[3].get_drawings()
    nm=np.arange(400,701,5)
    old=np.loadtxt('tools/fit/kr.csv',delimiter=',')
    dyes=[]
    for c,i in enumerate([97,94,96,95]):
        x,y=path(d,i)
        den=np.interp(nm,(x-351.977)*300/184.349+400,(574.599-y)/127.01)
        dyes.append(den)
        prev=old[:,4+c] if c!=3 else old[:,4:].sum(1)
        print('dye',i,'original rms/peak err',np.mean((den-prev)**2)**.5,abs(den-prev).max())
    spectral=[]
    for c,i in enumerate([18,17,16]):
        x,y=path(d,i)
        s=10**np.interp(nm,(x-74.651)/.40192+250,(474.77-y)/37.87,left=-100,right=-100)
        s[s<1e-10]=0
        spectral.append(s)
        print('sensitivity',i,'original rms/peak err',np.mean((s-old[:,c+1])**2)**.5,abs(s-old[:,c+1]).max())
    # Treat the measured visual neutral as a constraint on the sum of
    # normalized dyes. Only relative proportions come from the dye traces.
    a=np.maximum(np.array(dyes[:3]).T,0)
    a*=dyes[-1][:,None]/a.sum(1,keepdims=True)
    np.savetxt('tools/fit/kr.csv',np.c_[nm,np.array(spectral).T,a],delimiter=',',fmt='%.9g',header='nm,R,G,B,C,M,Y (E-88 F002_0491AC and F002_0492AC, neutral constrained)')
    e=np.linspace(-2.4,.4,1401)
    curves=[]
    for i in [4,2,3]:
        x,y=path(d,i)
        curves.append(np.interp(e,(x-71.271)/46.12675-3,(320.995-y)/46.12675))
    curves=np.array(curves).T
    assert np.max(np.diff(curves,axis=0))<=0
    np.savetxt('tools/fit/kr_curve.csv',np.c_[e,curves],delimiter=',',fmt='%.9g',header='log10_lux_seconds,Status_A_R,G,B (E-88 F002_0490AC)')
    x,y=path(d,46)
    # The reference log-grid in the publication is not quite equidistant.
    freq=[1,2,3,4,5,10,20,50,100,200,600]
    fx=[348.22,369.917,382.574,391.916,398.546,419.942,442.543,471.474,493.171,514.565,550.728]
    amplitude=[150,100,70,50,30,20,10,7,5,3,2,1]
    ay=[144.12,163.375,173.918,183.558,198.319,210.067,230.251,240.492,250.734,264.892,276.64,297.125]
    f=np.geomspace(2.5,80,101)
    at=np.interp(np.log(f),np.log(freq),fx)
    yy=np.interp(at,x,y)
    # 1, 10 and 100 percent ticks are 66.88 pt apart per decade.
    # The top frame marked 150 is inconsistent with that scale. Retain both
    # interpretations and fit the continuous log scale through the 3 ticks.
    top=np.exp(np.interp(yy,ay,np.log(np.array(amplitude)/100)))
    y=10**((163.375-yy)/66.877)
    print('max top-label vs log-scale discrepancy',np.max(abs(y-top)))
    fit_mtf(f,y)
    np.savetxt('tools/fit/kr_mtf.csv',np.c_[f,y,top],delimiter=',',fmt='%.8g',header='cyc_per_mm,relative_modulation_E88,alternative_upper_label')
    np.savetxt('tools/fit/kr_neutral.csv',np.c_[nm,dyes[-1]],delimiter=',',fmt='%.8g',header='nm,E88_visual_neutral_3200K')
if __name__=='__main__':extract(sys.argv[1])
