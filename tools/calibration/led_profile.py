"""Fit a narrow-band lamp model to the scanning camera's *other* photosites.
This profiles the scanner independently of the simulated negative. Do not use
the digital scenes to determine the lamp characteristics.
"""
import json,numpy as np, rawpy
from scipy.optimize import least_squares
from gold import root,channels
from pathlib import Path
nm=np.arange(380,781,5)
base=np.loadtxt('tools/fit/stocks/neg.csv',delimiter=',')[:,12]
sony=json.loads(Path('.lab/data/sony.json').read_text())['spectral_data']['data']['main']
sensor=np.array([sony[str(x)]for x in nm])
centres=np.array([625.,522.,455.])
widths=np.array([10.,13.,10.])
def field():
    ratios=[]
    for k,led in enumerate(channels):
        path=next(root.glob(f'clear-base/*-{led}-*.ARW'))
        with rawpy.imread(str(path)) as r:
            v=r.raw_image_visible
            h,w=v.shape
            v=v[h//4//2*2:3*h//4//2*2,w//4//2*2:3*w//4//2*2]
            white=r.white_level
            assert list(r.raw_pattern.flat)==[0,1,3,2]
            a=np.stack([v[::2,::2],v[::2,1::2],v[1::2,1::2],v[1::2,::2]],axis=-1)-np.array(r.black_level_per_channel,'f')
            a=a[a.max(-1)<.94*(white-r.black_level_per_channel[0])]
            a[:,1]=.5*(a[:,1]+a[:,3])
            rgb=np.median(a[:,:3],axis=0)
            print(led,white,len(a),rgb)
            ratios.append(rgb/rgb[k])
    return np.asarray(ratios)
def integrated(peak,sigma):
    return 10**(-base)*np.exp(-.5*((nm-peak)/sigma)**2)
def fit(values):
    out=[]
    for k,v in enumerate(values):
        def predict(x):
            a=integrated(*x)@sensor
            return a/a[k]
        x=np.array([centres[k],widths[k]])
        def f(q):
            return np.r_[(predict(q)-v)/(.004+.05*v),(q-x)/[5,3]]
        fit=least_squares(f,x,bounds=(x-[5,6],x+[5,6])).x
        print(k,'meas',v,'nominal',predict(x),'fit',fit,'prediction',predict(fit))
        out.append(fit)
    return np.array(out)
if __name__=='__main__':
    np.set_printoptions(precision=5)
    result=fit(field())
    np.save('.lab/work/lamps.npy',result)
