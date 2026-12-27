"""Optical integration errors with 32768 reproducible physical dye mixtures
per medium. Delta E here is a numerical precision check only. Each reference
is a direct double-precision integral of the same bands, before scan timing.
"""
from pathlib import Path
import sys,ctypes as ct
import numpy as np,colour
from probe import Model,V,I
from led import get,work
from visual_density import photopic
from scipy.ndimage import map_coordinates
sys.path.insert(0,'tools/fit')
from viewing import observer

def check(index,name,seed=195):
    cpp=Path('app/src/main/cpp')
    def rows(file):
        return np.array([[float(k.strip().rstrip('f')) for k in line.strip().strip('{},').split(',')]
            for line in (cpp/file).read_text().splitlines() if '{' in line])
    rng=np.random.default_rng(seed+index)
    model=Model('new')
    view=index in (2,3)
    if index==3:
        d=rows('kr_bands.inc')[:,:3]
        amounts=rows('kr_amount.inc')
        step=.1
    else:
        d=get(cpp,name+'Bands')[:,:3]
        amounts=get(cpp,name+'Amount')
        step=.0875 if view else .075
    lo=amounts.min(0); hi=amounts.max(0)
    if view:
        weights,M=observer(colour.SpectralShape(400,700,5) if index==3 else colour.SpectralShape(380,780,5))
    else:
        weights=get(cpp,name+'Bands')[:,3:]
        lo-=.075;hi+=.075
        assert lo.min()>=-.15 and hi.max()<2.85
    amount=rng.uniform(lo,hi,(32768,3)).astype('f')
    v=np.empty_like(amount)
    fn=model.d.optics
    fn.argtypes=[I,V,I,V];fn.restype=None
    fn(index,amount.ctypes.data,len(amount),v.ctypes.data)
    accurate=(10**(-amount@d.T))@weights
    if view: accurate=accurate@M.T
    else: accurate=np.log10(accurate)
    origin=0 if view else -.15
    nodes=np.indices((41,)*3).reshape(3,-1).T*step+origin
    direct=10**(-nodes@d.T)@weights
    # Same spectral factors at each node. Recreate the prior interpolation
    # convention to isolate numerical improvement from changes in the source.
    table=np.cbrt(direct@M.T) if view else np.log10(direct)
    interp=np.stack([map_coordinates(c.reshape((41,)*3),(amount.T-origin)/step,
                                order=1,mode='nearest')for c in table.T],1)
    if view:interp=interp**3
    def lab(p):
        return colour.XYZ_to_Lab(np.maximum(0,p@colour.RGB_COLOURSPACES['Display P3'].matrix_RGB_to_XYZ.T))
    def metrics(v):
        err=v-accurate
        result=[np.sqrt(np.mean(err**2)),np.percentile(abs(err),99),abs(err).max()]
        if view:result.extend(np.percentile(colour.delta_E(lab(accurate),lab(v),method='CIE 2000'),[50,95,99,100]))
        return np.array(result)
    simple,native=metrics(interp),metrics(v)
    print(name,'simple',simple,'native',native)
    assert np.all(np.isfinite(v)) and native[0]<simple[0]/10
    if view:assert native[-1]<.01
    else:assert native[2]<.00005
    return [name,*simple.tolist(),*native.tolist()]
if __name__=='__main__':
    print('n=32768 each. Errors per method: RMS, p99, max in log10 print exposure or linear P3, then dE00 p50/p95/p99/max where applicable')
    for i,name in enumerate(['gold','cs41','ra4','kr']):check(i,name)
