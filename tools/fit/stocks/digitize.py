"""Optional: uv run --with pymupdf --with numpy python digitize.py E7022.pdf H-1-5219t.pdf F13.pdf
Uses the vector paths of the exact editions listed in README.md."""
import sys
from pathlib import Path
import pymupdf, numpy as np
here=Path(__file__).parent
gold,tung,ir=[pymupdf.open(f) for f in sys.argv[1:]]
def get(page):
    ps=page.get_drawings()
    def sample(ids,xx,zero,unit,outside=None):
        pts=[]
        for j in ([ids] if isinstance(ids,int) else ids):
            for kind,*p in ps[j]['items']:
                if kind=='l':pts.extend(p)
                elif kind=='c':
                    for t in np.linspace(0,1,21):
                        u=1-t
                        pts.append(p[0]*u**3+p[1]*(3*u*u*t)+p[2]*(3*u*t*t)+p[3]*t**3)
                else:raise ValueError(kind)
        x,y=np.array(sorted(tuple(v) for v in pts)).T
        return np.interp(xx,x,(zero-y)/unit,left=outside,right=outside)
    return sample
def save(name,header,*arr):
    np.savetxt(here/(name+'.csv'),np.column_stack(arr),delimiter=',',header=header,fmt='%.8g')
g,t,d,r=get(gold[3]),get(tung[3]),get(tung[4]),get(ir[6])
nm=np.arange(380,781,5)
gs=[10**g(i,74.9+(nm-250)*.401,498.8,37.9,-16) for i in [range(99,128),range(77,99),range(63,77)]]
ts=[10**t(i,352.6+(nm-250)*.401,669.8,37.9,-16) for i in [112,111,110]]
td=[d(i,81.6+(nm-400)*.461,321.5,92.2) for i in [30,29,28,32]]
gd=[g(i,357.2+(nm-400)*.614,287.3,73.8) for i in [129,130]]
save('neg','nm,gold R G B,5219 R G B,5219 C M Y Dmin,gold mid Dmin',nm,*gs,*ts,*td,*gd)
nm=np.arange(380,936,5)
save('hie','nm,HIE Dmin+0.3,Dmin+0.6',nm,*[10**r(i,73.5+(nm-200)*.2506,188.2,30.4,-16) for i in [40,41]])
ev=np.arange(-8,8.01,.125)
# Gold data reference logH -1.14. 5219 use the camera-stop ticks, HIE tray D-76 midpoint chosen at logH -0.85.
gc=[g(i,81.7+(ev*np.log10(2)+1.86)*46.1,285.6,46.1) for i in [37,36,35]]
tc=[t(i,445.9+ev*11.53,306.9,61.5) for i in [95,93,94]]
hc=get(ir[5])(39,356.4+(ev*np.log10(2)+2.15)*46.1,271.8,46.1)
save('density','stops,gold R G B,5219 R G B,HIE D76',ev,*gc,*tc,hc)
freq=np.geomspace(2.55,68,64)
mt=[10**get(tung[2])(i,362.6+72.8*np.log10(freq),356.25,66.8) for i in [44,45,46]]
save('mtf','cycles/mm,5219 R G B,HIE',freq,*mt,10**r(99,349.8+72.9*np.log10(freq),88.5,66.8))
