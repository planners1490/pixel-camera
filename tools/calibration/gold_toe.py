"""Assess how the disagreement between the two E-7022 charts affects
Gold's blue toe. Data are relative to the clear border in the LED scans."""
from led import *
import sys
sys.path.insert(0,'tools/fit/stocks')
from densitometry import M,density
from scipy.optimize import least_squares,isotonic_regression
def main():
    stock=lambda path:np.loadtxt('tools/fit/stocks/'+path+'.csv',delimiter=',')
    raw=stock('density')[:,1:4]
    mono=lambda a:np.stack([isotonic_regression(x).x for x in a.T],1)
    bands=stock('neg')
    b=bands[:,12]
    mid=bands[:,11]
    cpp=Path('app/src/main/cpp')
    led=Led(cpp);dye=led.dye
    strip=mono(raw)
    cases=[]
    for n in (13,17):
        q=np.load(work/f'tiles{n}.npy')
        x,y=q[:,:2].T.astype(int)
        im=np.load(work/f'paired{n}.npz')['rgb']
        exp=Model('new-exposed').render(0,im,grain=0,sd=0)
        from cv2 import blur
        cases.append((blur(exp,(17,17))[y,x],q[:,5:]))
    ledset=[Led(cpp,shift=s)for s in [0,np.array([0,0,-5]),np.array([0,0,5])]]+[Led(cpp,profile=True)]
    print('Status M Dmin spectral, minimum curve, isotonic',density(M,b),raw.min(0),strip[0])
    for label,fog in [('current',strip[0]),('minimum',raw.min(0)),('midpoint',.5*(raw.min(0)+strip[0])),('spectral',density(M,b)),('first',raw[0])]:
        goal=raw-fog
        # Smooth derivative below published range, no extrapolated blue bump outside chart.
        stop=np.argmin(raw[:,2])
        goal[:stop,2]=goal[stop,2]
        goal=np.maximum(goal,0)
        if label=='current':goal=strip-strip[0]
        def calc(a):return density(M,b+dye@a)-density(M,b)
        v=np.array([least_squares(lambda a:calc(a)-u,np.maximum(.00005,u),bounds=(0,8),gtol=1e-12).x for u in goal])
        amounts=mono(v)
        print(label,'mid-dye spectral rms',round(np.mean((b[4:65]+dye[4:65]@amounts[64]-mid[4:65])**2)**.5,4),'check MAE',end=' ')
        for l in ledset:l.data=amounts
        for x,y in cases:
            print(np.round([l.score(x,y)['aligned'][0]for l in ledset],5),end=' ')
        print(flush=True)
if __name__=='__main__':main()
