"""Digitize the center (#1) of five ILFORD MULTIGRADE RC DELUXE curves.
Oct 2020, MULTIGRADE-RC-Papers-J20.pdf p.3 bottom left. 60 s, 20 C,
MULTIGRADE 1+9. Relative log exposure, reflection density. The 646 x 417
raster is the limiting precision. Retain source coordinates for auditing.
"""
from pathlib import Path
import numpy as np, pymupdf,sys
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq
root=Path(__file__).parent

def digitize(filename):
    with pymupdf.open(filename) as pdf:
        p=pdf[2]
        xref,=[x[0] for x in p.get_images() if p.get_image_rects(x[0])[0].y0>560 and p.get_image_rects(x[0])[0].x0<150]
        pix=pymupdf.Pixmap(pdf,xref)
        im=np.frombuffer(pix.samples,dtype=np.uint8).reshape(417,646,-1).mean(-1)
    # Track the middle of the five strokes above their common crossover.
    # Labels "3" and "00" sit outside the curve bundle.
    pts=[]
    for y in range(67,218):
        x=np.where(im[y,:580]<75)[0]
        groups=[g for g in np.split(x,np.where(np.diff(x)>1)[0]+1) if len(g)>=2]
        if y in range(85,106):
            groups=[g for g in groups if 320-(y-85)*.3<g.mean()<428-(y-85)]
        if len(groups)==5:
            pts.append((groups[2].mean(),y))
    assert len(pts)>100
    # The neighbouring strokes merge through the toe and the shoulder.
    # Follow the centre by hand in the merged regions, not the outer edge.
    toe=[(4,332.5),(133,332.5),(190,332),(202,331.7),(213,330),
         (220,327),(226,323),(231,319),(236,314),(240,310),(248,301),
         (253,294),(257,288),(262,281),(267,273),(271,266),(276,258),
         (280,250),(285,240),(290,230),(295,220)]
    knee=[(392,65),(401,63.7),(414,62.7),(435,62),(480,61),(519,60.5)]
    pts=np.array(toe+pts[::-1]+knee)
    col,row=pts.T
    # Fit grid over 0...4 log exposure at 0.5 intervals, 0...2.5 D.
    logH=(col-3.75)/128.90
    density=(339.6-row)/133.45
    raw=np.column_stack([col,row,logH,density])
    np.savetxt(root/'mgrc_trace.csv',raw,delimiter=',',fmt='%.8g',header='x,y,logH,D')
    return raw
def curve():
    col,row,x,d=np.loadtxt(root/'mgrc_trace.csv',delimiter=',').T
    # Smooth the raster origin to about 1.8 px. Plateaux are constant.
    order=np.argsort(x)
    xx=np.arange(-.25,4.51,1/1024)
    inv=np.interp(xx,x[order],d[order])
    v=gaussian_filter1d(np.maximum.accumulate(inv),.014*1024)
    forward=PchipInterpolator(xx,v)
    logh=np.arange(0,4.00001,1/128)
    paper=forward(logh)
    H=lambda D:brentq(lambda t:forward(t)-D,0,4)
    ref=H(-np.log10(.18))
    gray=H(paper[0]+.04)
    end=H(paper[0]+.9*(paper[-1]-paper[0]))
    hd=np.loadtxt(root/'density.csv',delimiter=',')
    bounds=np.interp([-2.5,2.5],hd[:,0],hd[:,7])
    print('MGRC DELUXE #1, HIE density at +/-2.5 EV',bounds,'range',np.ptp(bounds),'ISO R nearest',min([160,130,110,90,70,60,50],key=lambda R:abs(R-100*np.ptp(bounds))))
    print('Trace points',len(x),'Dmin/max',paper[[0,-1]],'H18',ref,'D above fog to 90% range',end-gray)
    print('Curve vs trace RMS D',np.mean((np.interp(x,logh,paper)-d)**2)**.5)
    assert np.min(np.diff(paper))>=-1e-9
    return ref,paper
if __name__=='__main__':
    digitize(sys.argv[1])
    curve()
