"""Compare scene-linear C++ exposure against a direct spectral calculation.
All models see the same RGB. This isolates material reconstruction before
metering, negative chemistry, scanner or paper. HIE here is visible red only.
"""
import numpy as np, colour, csv,sys
from pathlib import Path
from probe import Model
from spectra import chart,surfaces,sun,sunlight,lamp,daylights,inputs,nm
STOCKS=['GOLD','Tungsten','HIE-visible','Kodachrome']
def cases(group):
    if group=='dev':
        mats=surfaces()[1]
        yield 'BabelColor24',chart(),[sunlight,lamp]
        yield 'Morimoto62',mats,[sunlight,lamp]
        yield 'JapanDaylight477',mats,np.vstack(list(daylights()))
        for group,names in [('LED',['LED-B1','LED-B3','LED-B5','LED-RGB1','LED-V1']),
                            ('fluorescent',['FL1','FL3','FL7','FL11','FL3.6']),
                            ('discharge',['HP1','HP3','HP5'])]:
            yield group,mats,[sun(n)for n in names]
    else:
        path=Path(colour.__file__).parent/'quality/datasets/tcs_cfi2017_5_nm.csv.gz'
        table=np.genfromtxt(path,delimiter=',')
        table=table[np.isfinite(table[:,0])]
        table=table[(table[:,0]>=380)&(table[:,0]<=780)]
        assert table.shape==(81,100) and np.array_equal(table[:,0],nm),table.shape
        ref=table[:,1:].T
        assert np.all(np.isfinite(ref)) and ref.min()>=0 and ref.max()<=1.1
        yield 'CIE99',ref,[sunlight,lamp]
        yield 'CIE99-Daylight477',ref,np.vstack(list(daylights()))
        yield 'CIE99-LED',ref,[sun(n) for n in ['LED-B2','LED-B4','LED-BH1','LED-V2']]
        yield 'CIE99-FL',ref,[sun(n) for n in ['FL2','FL5','FL8','FL12','FL3.13']]
        yield 'CIE99-Discharge',ref,[sun(n) for n in ['HP2','HP4']]
def compare(patches,lights,models):
    for t in (False,True):
        scene,truth=inputs(t,patches,lights)
        assert np.all(truth>0)
        for stock,idx in ([(1,slice(0,3))] if t else [(0,slice(0,3)),(2,slice(3,4)),(3,slice(4,7))]):
            target=truth[:,idx]
            pred=[model.layer(stock,scene)[:,:target.shape[1]]for model in models]
            assert np.isfinite(pred).all()
            e=np.log2(np.maximum(1e-10,pred)/target)
            reshape=lambda x:x.reshape((len(models),len(lights),len(patches),-1))
            yield stock,reshape(e),int((scene.min(1)<0).sum())
def report(group):
    models=[Model('base'),Model('new')]
    path=Path('.lab/work')/('spectral-'+group+'.csv')
    with path.open('w') as out:
        writer=csv.writer(out)
        writer.writerow(['set','illuminant','surfaces','lights','stock','negativeRGB','base_RMSE_EV',
            'new_RMSE_EV','base_MAE_EV','new_MAE_EV','base_P95abs_EV','new_P95abs_EV','surfaces_improved'])
        for name,patches,lights in cases(group):
            summary={}
            for stock,e,neg in compare(patches,lights,models):
                groups=[('all',e)]+([('D65',e[:,:1]),('3200K',e[:,1:])] if name in ('BabelColor24','Morimoto62','CIE99') else [])
                for label,d in groups:
                    n=d.shape[1]
                    rms=np.sqrt(np.mean(d**2,axis=(1,2,3)))
                    mae=np.mean(abs(d),axis=(1,2,3))
                    tail=np.percentile(abs(d),95,axis=(1,2,3))
                    by_mat=(d**2).mean((1,3))
                    improved=int(np.sum(by_mat[1]<by_mat[0]))
                    nneg=neg
                    if label!='all':
                        rgb=inputs(stock==1,patches,[lights[int(label=='3200K')]])[0]
                        nneg=(rgb.min(1)<0).sum()
                    writer.writerow([name,label,len(patches),n,STOCKS[stock],nneg,
                           *np.r_[rms,mae,tail].round(8),improved])
                    if label=='all':summary[stock]='%.4f->%.4f'%tuple(rms)
            print(name,len(patches),len(lights),*[STOCKS[i]+' '+summary[i] for i in range(4)],flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ('dev','final')
    report(sys.argv[1])
