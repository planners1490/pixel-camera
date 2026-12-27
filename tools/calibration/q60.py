"""Gamut feasibility only. The Q60-K3 slide supplies measured transmitted
colours, NOT the original exposures. A separate best mixture per patch
is an optimistic diagnostic, not a predictive camera Delta E benchmark.
"""
from pathlib import Path
from visual_density import photopic
from led import before,work
from scipy.optimize import least_squares
import numpy as np,colour,sys
def batch(tag):
    rows=(Path('.lab/data')/('K3'+tag+'.Q60')).read_text(encoding='latin1').splitlines()
    print(' '.join(r for r in rows if 'SERIAL' in r or 'MATERIAL' in r))
    data=[r.split() for r in rows[rows.index('BEGIN_DATA')+1:rows.index('END_DATA')] if r and not r.startswith('#')]
    assert len(data)==264
    return [r[0]for r in data],np.asarray([r[1:7] for r in data],float)
def support(cpp):
    dye,_=photopic(cpp)
    rows=(cpp/'kr_amount.inc').read_text().splitlines()
    a=np.array([[float(x.strip().rstrip('f'))for x in r.strip().strip('{},').split(',')] for r in rows if '{' in r])
    shape=colour.SpectralShape(400,700,5)
    cm=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape).values
    w=cm*colour.SDS_ILLUMINANTS['D50'].copy().align(shape).values[:,None]
    w=w/w.sum(0)
    # Compute CIELAB directly from XYZ normalized by the matching white.
    def lab(a):
        x,y,z=10**(-dye@a)@w
        v=np.array([x,y,z])
        u=np.where(v>(6/29)**3,np.cbrt(v),v*(29/6)**2/3+4/29)
        return np.array([116*u[1]-16,500*(u[0]-u[1]),200*(u[1]-u[2])])
    return lab,(a.min(0),a.max(0))
def test(tag):
    ids,q=batch(tag)
    xyz=q[:,:3]/100
    targets=q[:,3:]
    result=[]
    for version,cpp in [('base',before),('new',Path('app/src/main/cpp'))]:
        lab,(lo,hi)=support(cpp)
        opt=np.array([least_squares(lambda a:lab(a)-t,(lo+hi)/2,bounds=(lo,hi),xtol=1e-9).x for t in targets])
        fit=np.array([lab(a) for a in opt])
        e=np.linalg.norm(fit-targets,axis=1)
        de=colour.delta_E(targets,fit,method='CIE 2000')
        print(version,'mixture residual dE76 mean %.3f p90 %.3f at most 1: %d / %d'%(e.mean(),np.percentile(e,90),np.sum(e<=1),len(e)))
        print('dE00 of least squares Lab fit: mean %.3f p90 %.3f max %.3f'%(de.mean(),np.percentile(de,90),de.max()))
        for k,amount in [('Dmin',lo),('Dmax',hi)]:
            i=ids.index(k)
            print(k,'Y=%.4f%% measured'%q[i,1],'measured Lab',targets[i],'model endpoint Lab',lab(amount).round(3))
        result.extend([e,de])
    np.savetxt(work/('q60-'+tag+'.csv'),np.array(result).T,delimiter=',',header='min_dE76_base,dE00_base,min_dE76_new,dE00_new')
if __name__=='__main__':test('199910'if sys.argv[1]=='final' else '199909')
