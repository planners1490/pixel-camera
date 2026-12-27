"""Native neutral-step checks, on the 800T chart and the Kodak sheets.
Comparisons to fitting targets check implementation, not independent accuracy.
"""
import os,sys
from led import *
from visual_density import photopic
sys.path.insert(0,'tools/fit/stocks')
from densitometry import M,A,density
def check(k,name):
    os.environ.update(FIXGAIN='1',PH_LEDW='0',IR_NIRSHARE='0',IR_EXP='1')
    cpp=before if name=='base' else Path('app/src/main/cpp')
    opt=Model(name+'-negative')
    ev=np.arange(-8,8.01,.125)
    d=np.loadtxt('tools/fit/stocks/density.csv',delimiter=',')
    b=np.loadtxt('tools/fit/stocks/neg.csv',delimiter=',')
    a=np.loadtxt('tools/fit/stocks/cs800.csv',delimiter=',')
    if k==3:ev=np.linspace(-1.724,1.076,129)/np.log10(2)
    # Isolate constant frames to avoid edge/veiling bias.
    data=[]
    refscale=opt.reference(k)
    for v in ev:
        y=opt.render(k,np.full((12,12,3),.18*2**v/refscale,'f'),grain=0,halation=0,sd=0)
        data.append(y[5,5].copy())
    data=np.array(data)
    if k==3:
        ref=np.loadtxt('tools/fit/kr_curve.csv',delimiter=',')
        goal=np.array([np.interp(ev*np.log10(2)-.676,ref[:,0],v)for v in ref[:,1:].T]).T
        basis,_=photopic(cpp)
        p=density(A[4:65]/A[4:65].sum(0),data@basis.T)
    elif k==2:
        p=-np.log10(data[:,:1])+d[0,-1]
        goal=d[:,7:]
    else:
        bands='goldBands'if k==0 else ('visionBands'if name=='base' else 'cs41Bands')
        basis=get(cpp,bands)[:,:3]
        fog=(b[:,12]if k==0 else (b[:,10]if name=='base' else get(cpp,'cs41Base')[:,0]))
        p=density(M,fog+data@basis.T)-density(M,fog)
        goal=(d[:,1:4] if k==0 else a[:,1:4])
        goal=goal-goal[:1]
    error=p-goal
    print(name,k,'RMSE D %.7f max %.7f'%(np.sqrt(np.mean(error**2)),np.max(abs(error))),'neutral mid',p[64].round(3),flush=True)
    np.savetxt(work/f'strip-{k}-{name}.csv',np.column_stack([ev,goal,p]),delimiter=',',fmt='%.8g',header='ev,target,simulated')
if __name__=='__main__':
    for k in range(4):
        for version in ['base','new']:check(k,version)
