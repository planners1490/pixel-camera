"""Read the rotated vector chart in Kodak Basic-Color-Filters-W2-25.pdf.
Diffuse optical density D -> transmittance 10^-D. The plot is truncated at
D=3, and at 900 nm. Mark the two extrapolations explicitly in the last column.
"""
import sys,pymupdf,numpy as np
from pathlib import Path
def trace(path):
    p=pymupdf.open(path)[0]
    d=p.get_drawings()
    box=d[0]['rect']*p.rotation_matrix
    a=[]
    for i in (81,82):
        for kind,*points in d[i]['items']:
            pts=np.array([tuple(q*p.rotation_matrix)for q in points])
            if kind=='l':a.extend(map(tuple,pts))
            elif kind=='c':
                t=np.linspace(0.,1.,41)
                a.extend(map(tuple,np.c_[(1-t)**3,3*t*(1-t)**2,3*t*t*(1-t),t**3]@pts))
            else:raise ValueError(kind)
    x,y=np.array(sorted(a)).T
    w=300+600*(x-box.x0)/box.width
    D=3*(box.y1-y)/box.height
    return w,D

def write(path):
    w,D=trace(path)
    nm=np.arange(380,936,5)
    # Blue/green are below the chart floor. Hold the last red value past 900.
    trans=np.where(nm<w.min(),0.,10**-np.interp(nm,w,D))
    valid=(nm>=w.min())&(nm<=w.max())
    np.savetxt(Path(__file__).with_name('wratten.csv'),np.c_[nm,trans,valid],delimiter=',',fmt='%.9g',
               header='nm,Wratten_2_No_25_T,inside_plotted_trace')
    print('plotted extent',w.min(),w.max(),'50pct nm',np.interp(.5,trans,nm))
    print(np.c_[nm,trans][38:50])
if __name__=='__main__':write(sys.argv[1])
