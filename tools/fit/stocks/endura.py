"""Digitise the vector paths on pp. 4-5 of Kodak ENDURA Premier Paper E-4070 (March 2013).
Usage: python tools/fit/stocks/endura.py .lab/data/E4070.pdf
"""
import sys
from pathlib import Path
import numpy as np, pymupdf
pdf=pymupdf.open(sys.argv[1])
out=Path(__file__).parent
def trace(p,i,t,origin,span,low=None):
    xy=[]
    for kind,a,b,c,d in pdf[p-1].get_drawings()[i]['items']:
        assert kind=='c'
        for f in np.linspace(0,1,65):
            g=1-f
            xy.append(tuple(a*g**3+b*(3*g*g*f)+c*(3*g*f*f)+d*f**3))
    x,y=np.array(sorted(xy)).T
    return np.interp(t,x,(origin-y)/span,left=low,right=low)
e=np.arange(-3,0.001,1/64)
nm=np.arange(380,781,5)
# Grid and tick marks in PDF points. Curves list order is R,G,B or C,M,Y.
d=np.array([trace(4,i,549.21+e*61.51,257.17,61.54)for i in [8,9,10]])
s=np.array([10**trace(4,i,350.59+(nm-250)*.40098,391.53,37.895,-20)for i in [17,16,15]])
a=np.array([trace(5,i,76.83+(nm-400)*.61477,270.92,73.74)for i in [26,27,28]])
assert np.all(np.abs(nm[s.argmax(axis=1)]-[700,550,470])<15)
assert np.all(np.abs(nm[a.argmax(axis=1)]-[650,550,445])<15)
for name,header,values in [('ra4','log H,Status A R G B',np.column_stack([e,d.T])),('endura','nm,relative linear R G B,normalized C M Y diffuse densities',np.column_stack([nm,s.T,a.T]))]:
    np.savetxt(out/f'{name}.csv',values,delimiter=',',header=header,fmt='%.9g')
