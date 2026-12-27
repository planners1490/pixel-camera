"""Measure actual aperture-integrated density noise, not the input noise amplitude."""
import os,sys
sys.path.insert(0,'tools/fit/stocks')
from led import *
from grain_stats import aperture
from densitometry import M
from measure import scanner
import cv2 as cv
def check(stock,version,w=3456):
    os.environ['FIXGAIN']='1'
    cpp=before if version=='base'else Path('app/src/main/cpp')
    l=Led(cpp)
    optical=Model(version+'-negative')
    if stock:
        basis=get(cpp,'visionBands' if version=='base' else 'cs41Bands')[:,:3]
        fog=np.loadtxt('tools/fit/stocks/neg.csv',delimiter=',')[:,10] if version=='base' else get(cpp,'cs41Base')[:,0]
        l.dye=basis
        l.signals=M*10**(-fog[:,None]);l.signals/=l.signals.sum(0)
        target=np.loadtxt('tools/fit/stocks/granularity.csv',delimiter=',')
        cs=np.loadtxt('tools/fit/stocks/cs800.csv',delimiter=',')
        def slope(y):return np.polyfit(cs[48:81,0]*np.log10(2),y[48:81],1)[0]
        ratio=slope(cs[:,1:4])/slope(cs[:,4:7])
    n=6
    im=np.full((256,w,3),.18/optical.reference(stock),'f')
    stops=np.array([-5,-3,-1,0,1,3])
    for i,e in enumerate(stops):
        im[:,i*w//n:(i+1)*w//n]*=2.**(e)
    dyes=optical.render(stock,im,grain=1,halation=0,sd=0)
    D=scanner(l,dyes)
    # Densitometer averages transmitted light over the aperture.
    d=-np.log10(cv.filter2D(10**(-D),-1,aperture(.024*w/36)))
    print(version,'stock',stock,'long edge',w)
    summary=[]
    for i,e in enumerate(stops):
        a=d[24:-24,i*w//n+42:(i+1)*w//n-42].reshape(-1,3)
        sigma=np.std(a.astype(float),0)
        corr=np.corrcoef(a.T)[np.triu_indices(3,1)]
        ref=np.zeros(3)if not stock else target[64+8*e,1:]*ratio
        summary.append(np.r_[e,a.mean(0),sigma,corr,ref])
        print(e,'mean',np.round(a.mean(0),3),'rms',np.round(sigma,5),'corr',np.round(corr,2),'ref',np.round(ref,5)if stock else '-')
    result=np.array(summary)
    if stock:
        rmse=np.sqrt(np.mean((result[:,4:7]-result[:,-3:])**2))
        print('RMS vs unadjusted 5219 scaled proxy',round(rmse,7))
        updated=get(Path('app/src/main/cpp'),'csRmsBalance')[0]
        expected=result[:,-3:]*updated
        print('RMS vs scan-informed proxy',round(np.mean((result[:,4:7]-expected)**2)**.5,7))
        result=np.c_[result,expected]
    return result
if __name__=='__main__':
    # 3456 px is the nominal reference, additional sample pitches test
    # whether pitch-dependent noise is being mistaken for grain strength.
    for stock in (0,1):
        for version in ('base','new'):
            rows=[]
            for width in [2048,3456,4096,6144,8160]:
                data=check(stock,version,width)
                rows.extend(np.c_[np.full(len(data),width),data])
                assert np.isfinite(data).all() and (data[:,4:7]>0).all()
            np.savetxt(work/f'grain-{stock}-{version}.csv',rows,delimiter=',',fmt='%.8g',
                header='width,ev,D_R,D_G,D_B,rms_R,rms_G,rms_B,corrRG,corrRB,corrGB,priorR,priorG,priorB'+(',balancedR,balancedG,balancedB' if stock else ''))
