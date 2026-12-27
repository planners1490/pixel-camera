"""Estimate positive layer responses from linear Rec.2020. All fitting is offline.
Run from the project root. External data and citations are listed in checkpoints/film-24.
"""
import numpy as np, json, csv
from pathlib import Path
import colour

data=Path('.lab/data')
fit=Path('tools/fit')
nm=np.arange(380.,781,5)
shape=colour.SpectralShape(380,780,5)
xyz=colour.MSDS_CMFS['CIE 1931 2 Degree Standard Observer'].copy().align(shape).values
observer=xyz@colour.RGB_COLOURSPACES['ITU-R BT.2020'].matrix_XYZ_to_RGB.T
def bb(k):return 1/(nm**5*np.expm1(1.438777e7/(k*nm)))
def sun(n):return colour.SDS_ILLUMINANTS[n].copy().align(shape).values
sunlight=sun('D65')
lamp=bb(3200)
def read(file):return np.loadtxt(fit/file,delimiter=',')
neg=read('stocks/neg.csv')
kr=read('kr.csv')
hie=read('stocks/hie.csv')
filter25=read('stocks/wratten.csv')
def transmission(w):
    return np.interp(w,filter25[:,0],filter25[:,1])
weights=read('stocks/integration.csv')
assert np.array_equal(weights[:len(nm),0],nm)
r=weights[:len(nm)]
vis=r[:,10]
slide=r[:,7:10]
S=np.column_stack((r[:,1:4],vis,slide))
T=r[:,4:7]
def surfaces():
    z=json.loads((data/'aces.json').read_text())['spectral_data']['data']['main']
    aces=np.array([z[str(int(w))] for w in nm]).T
    rows=csv.reader((data/'Reflectance_v1-2.csv').open())
    natural=np.array([r[4:] for r in rows if r[2]=='TRUE'],float)
    assert natural.shape==(307,81) and aces.shape==(190,81)
    good=(np.arange(len(natural))%5)!=0
    return np.concatenate([aces,natural[good]]),natural[~good]
def daylights():
    for name,start in [('DifferentLocations',11),('TimeLapse',10)]:
        rows=list(csv.reader((data/('Daylight_'+name+'_v1-2.csv')).open()))[2:]
        v=np.array([r[start:]for r in rows],float)
        # Average to 5 nm bins (edge wavelengths are truncated).
        yield np.array([v[:,max(0,i-2):i+3].mean(1)for i in range(0,401,5)]).T
def chart():
    return np.stack([v.copy().align(shape).values for v in colour.SDS_COLOURCHECKERS['BabelColor Average'].values()])
def inputs(tungsten,patches,lights):
    ref,sens=(lamp,T) if tungsten else (sunlight,S)
    lights=np.asarray(lights)
    lights=lights*(ref@xyz[:,1])/(lights@xyz[:,1:2])
    radiance=(patches[None,:,:]*lights[:,None,:]).reshape(-1,len(nm))
    rgb=(radiance@observer)/(ref@observer)
    direct=(radiance@sens)/(ref@sens)
    return rgb,direct
def grid():
    y,x=np.mgrid[0:1:33j,0:1:33j].reshape(2,-1)
    return np.vstack([np.roll(np.stack([np.ones_like(x),x,y],1),i,axis=1) for i in range(3)])
def sample(tab,x):
    # Same bilinear interpolation as native face().
    x=np.maximum(x,0); mx=np.maximum(1e-15,x.max(1,keepdims=True))
    k=x.argmax(1); q=(np.arange(len(x)),)
    u=(32*x/mx)[q[0],(k+1)%3];v=(32*x/mx)[q[0],(k+2)%3]
    i,j=[np.minimum(31,x.astype(int))for x in (u,v)]
    a=k*1089+33*j+i
    u=(u-i)[:,None];v=(v-j)[:,None]
    return mx*((1-v)*((1-u)*tab[a]+u*tab[a+1])+v*((1-u)*tab[a+33]+u*tab[a+34]))
def norm(x):
    return x/x.sum(1,keepdims=True)
