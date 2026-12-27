"""Measured materials and specified illuminants, conditional response test.
Flicker and brightness are synthetic inputs, not attributed to the scans.
Both profile and non-profile estimates get the same raw colour. The metadata
variants use the tabulated white, or the same white with controlled error.
"""
from spectral_report import cases,STOCKS,inputs
from spectra import surfaces,xyz,bb
from illuminants import uv
from probe import Model
import csv,sys,numpy as np

def conditions(name,white):
    yield 'fixed',12,(0,0),False
    yield 'low_no_metadata',6,(0,0),False
    yield 'low_white',6,white,False
    yield 'mains_no_white',6,(0,0),True
    yield 'mains_white',6,white,True
    for flicker in [False,True]:
        for phi in np.linspace(0,2*np.pi,8,endpoint=False):
            q=white+.008*np.array([np.cos(phi),np.sin(phi)])
            yield ('mains_perturbed'if flicker else 'low_perturbed'),6,q,flicker

def report(group):
    model=Model('new')
    output=open('.lab/work/illumination-'+group+'.csv','w')
    w=csv.writer(output)
    w.writerow(['name','stock','scenario','rms_EV','mae_EV','p95_abs_EV','active_fraction','ir_weight'])
    for name,raw,lights in cases(group):
        if name.endswith('Daylight477') or name=='JapanDaylight477' or name=='BabelColor24':continue
        if name in ('Morimoto62','CIE99'):
            name='thermal control'
            lights=[bb(n)for n in [2600,3200,3900]]
        results={}
        for lamp in lights:
            white=uv(lamp@xyz)
            for t in (False,True):
                x,y=inputs(t,raw,[lamp])
                for k,idx in ([(1,slice(0,3))]if t else [(0,slice(0,3)),(2,slice(3,4)),(3,slice(4,7))]):
                    for label,ev,p,flicker in conditions(name,white):
                        val,state=model.condition(k,x,ev,p,flicker)
                        truth=y[:,idx]
                        errors=np.log2(np.maximum(val[:,:truth.shape[1]],1e-10)/truth)
                        results.setdefault((k,label),[]).append((errors,state))
        agg={}
        for (k,label),values in sorted(results.items()):
            err,state=zip(*values)
            state=np.mean(state,0)
            err=np.asarray(err)
            stats=[np.mean(err**2)**.5,np.mean(abs(err)),np.percentile(abs(err),95)]
            w.writerow([name,STOCKS[k],label,*np.round(stats,7),state[0],state[2]])
            agg.setdefault(label,[]).append(stats[0])
        print(name,'RMS EV GOLD/800/HIE-red/KR')
        for key in ('fixed','low_no_metadata','low_white','low_perturbed','mains_white','mains_perturbed'):
            print('  ',key,np.round(agg[key],4))
    output.close()
if __name__=='__main__':
    assert sys.argv[1] in ('dev','final')
    report(sys.argv[1])
