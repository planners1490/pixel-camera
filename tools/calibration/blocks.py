"""Conditional uncertainty from spatial resampling within each registered
photograph. The EV and registration are fixed. This does not imply that
another roll, lab, lens, illuminant or scene would follow these intervals.
"""
import numpy as np,json,sys
from led import work
def one(n):
    a,b=[dict(np.load(work/f'scores-{n}-{k}.npz')) for k in ('base','new')]
    assert np.array_equal(a['xy'],b['xy']) and np.array_equal(a['truth'],b['truth'])
    h,w=a['D'].shape[:2]
    xy=a['xy']
    delta=abs(b['pred']-b['truth']).mean(1)-abs(a['pred']-a['truth']).mean(1)
    ret={}
    for nx,ny in [(4,3),(8,6),(12,8)]:
        bins=np.floor(xy[:,0]*nx/w)+nx*np.floor(xy[:,1]*ny/h)
        ix,counts=np.unique(bins,return_counts=True)
        sums=np.array([delta[bins==i].sum()for i in ix])
        rng=np.random.default_rng(8361+int(n))
        sample=rng.integers(0,len(ix),size=(5000,len(ix)))
        draws=np.sum(sums[sample],1)/np.sum(counts[sample],1)
        lo,hi=np.percentile(draws,[2.5,97.5])
        ret[f'{nx}x{ny}']=dict(mean=float(delta.mean()),low=float(lo),high=float(hi),blocks=len(ix),wins=int(np.sum(sums<0)))
    print(n,ret['8x6'])
    (work/f'blocks{n}.json').write_text(json.dumps(ret,indent=1))
if __name__=='__main__':
    for k in sys.argv[1:]:one(k)
