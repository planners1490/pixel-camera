"""End-to-end neutral HIE print against the digitized MGRC #1 curve."""
from led import get,work
from probe import V,I,Model
import numpy as np,os
from pathlib import Path
p=Path('tools/fit/stocks')
def main():
    x,y,h,d=np.loadtxt(p/'mgrc_trace.csv',delimiter=',').T
    m=Model('new')
    timing=get(Path('app/src/main/cpp'),'silverTiming')[0,0]
    a=np.ascontiguousarray(timing-h,'f')
    q=np.empty_like(a)
    m.d.monoPrint.argtypes=[V,I,V]
    m.d.monoPrint.restype=None
    m.d.monoPrint(a.ctypes.data,a.size,q.ctypes.data)
    err=-np.log10(q)-d
    print('MGRC #1 trace points',len(x),'native RMS, peak D',np.mean(err**2)**.5,np.abs(err).max())
    print('max and min reflectance',q.max(),q.min())
    assert np.max(abs(err))<.025
    # Full neutral path. Prevent the meter or a guide changing the strip.
    os.environ.update(FIXGAIN='1',IR_NIRSHARE='0',PH_LEDW='0',IR_EXP='1')
    hd=np.loadtxt(p/'density.csv',delimiter=',')[:,[0,-1]]
    s=get(Path('app/src/main/cpp'),'silverPaper')[:,0]
    rows=[]
    for ev,density in hd:
        v=m.render(2,np.full((12,12,3),.18*2**ev,'f'),sd=0,grain=0,halation=0)
        target=np.interp((timing+hd[64,1]-density)*128,np.arange(len(s)),s)
        rows.append([ev,density,target,-np.log10(v[5,5,0])])
    vals=np.asarray(rows)
    print('HIE D76 + enlarger + reflection density RMS vs double calculation',np.mean((vals[:,2]-vals[:,3])**2)**.5)
    print('HIE print at 18% reference',10**(-vals[64,-1]))
    assert np.max(abs(vals[:,2]-vals[:,3]))<.00002
    np.savetxt(work/'silver-strip.csv',vals,delimiter=',',header='stops,negative_D,paper_target_D,paper_native_D')
if __name__=='__main__':main()
