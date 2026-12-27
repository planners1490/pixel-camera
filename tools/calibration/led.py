"""Predict scanner RGB density with a finite-width LED response.
Compare in density space before any choice of positive process or colour grade.
"""
from probe import Model
from led_profile import sensor,centres,widths
from pathlib import Path
import numpy as np, re,json
from scipy.optimize import minimize_scalar
work=Path('.lab/work')
before=Path('checkpoints/film-24/before/cpp')
def get(path,key):
    table=(path/'neg_data.inc').read_text().split('float '+key+'[')[1].split('={')[1].split('};')[0]
    return np.array([[float(x.strip().strip('f')) for x in line.strip().strip('{},').split(',')] for line in table.splitlines() if '{' in line])
def load(n,lib='base'):
    model=Model(lib)
    raw=np.load(work/f'tiles{n}.npy')
    rgb=raw[:,2:5]
    big=np.load(work/f'paired{n}.npz')['rgb']
    auto=model.gain(0,big)
    return np.log2(np.maximum(model.layer(0,rgb)*auto/.18,1e-8)),raw[:,5:],auto
class Led:
    def __init__(self,cpp=before,shift=0,spread=1,profile=False):
        self.dye=get(cpp,'goldBands')[:,:3]
        self.data=get(cpp,'goldAmount')
        nm=np.arange(380,781,5)
        self.signals=np.zeros((len(nm),3))
        lamps=np.load(work/'lamps.npy') if profile else np.column_stack([centres,widths])
        for k,(led,sigma) in enumerate(lamps):
            off=np.broadcast_to(shift,(3,))[k]
            self.signals[:,k]=np.exp(-.5*((nm-led-off)/(sigma*spread))**2)
        # Integrate each LED through Dmin and the matching ILCE-7CM2 photosite.
        self.signals*=sensor
        self.signals*=10**(-np.loadtxt('tools/fit/stocks/neg.csv',delimiter=',')[:,12:13])
        self.signals/=self.signals.sum(0)
        self.basis=self.signals.T@self.dye
        self.x=np.arange(-8,8.01,.125)
    def amount(self,x):
        return np.stack([np.interp(x[:,i],self.x,self.data[:,i]) for i in range(3)],axis=-1)
    def calc(self,x):
        return -np.log10((10**(-(self.amount(x)@self.dye.T)))@self.signals)
    def score(self,x,y):
        def metrics(err):
            return np.round([np.abs(err).mean(),np.sqrt((err**2).mean()),np.percentile(abs(err),90),np.abs(err-err.mean(1,keepdims=True)).mean(),*err.mean(0)],6).tolist()
        ev=minimize_scalar(lambda e:np.abs(self.calc(x+e)-y).mean(),bounds=(-5,5),method='bounded').x
        return {'direct':metrics(self.calc(x)-y),'ev':round(ev,4),'aligned':metrics(self.calc(x+ev)-y)}
if __name__=='__main__':
    led=Led()
    print(led.basis)
    for n in (13,17):
        x,y,g=load(n)
        scores=led.score(x,y)
        print(n,g,scores)
        p=led.calc(x+scores['ev'])
        for k in range(3):
            print('k',k,'x, observed D, predicted D, error by EV')
            for i in range(-5,5):
                z=(x[:,k]>i-.5)&(x[:,k]<=i+.5)
                if z.sum()>8:print(i,z.sum(),np.round(np.median(np.c_[y[z,k],p[z,k],p[z,k]-y[z,k]],0),3))
