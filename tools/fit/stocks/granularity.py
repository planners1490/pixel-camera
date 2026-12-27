"""Extract 5219 diffuse RMS data. Kodak H-1-5219t, p4, Rev 7-15.
Pass the same PDF used in digitize.py. Densitometer curve -> exposure ->
sigma for each channel, with the two ordinates on their own scales.
"""
from pathlib import Path
import pymupdf,sys,numpy as np
paths=pymupdf.open(sys.argv[1])[3].get_drawings()
def curve(n,slice_=slice(None)):
    a=paths[n]['items'][slice_]
    assert all(i[0]=='l'for i in a)
    return np.array([i[1] for i in a]+[a[-1][2]]).T
root=Path(__file__).parent
d=np.loadtxt(root/'density.csv',delimiter=',')
columns=[]
for i,(den,g)in enumerate([(47,curve(49,slice(116,None))),(46,curve(49,slice(0,116))),(45,curve(48))]):
    x,y=curve(den)
    loc=np.interp(d[:,4+i],(345.05-y)/61.28,x)
    sd=10**((345.05-np.interp(loc,*g))/57.85-3)
    columns.append(sd)
res=np.column_stack([d[:,0],*columns])
np.savetxt(root/'granularity.csv',res,delimiter=',',fmt='%.8g',header='stops,5219 R G B diffuse density sigma at 48 um')
print(res[::16])
