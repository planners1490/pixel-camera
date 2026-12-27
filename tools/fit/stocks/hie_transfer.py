"""Joint fit of the HIE emulsion and the support return to Kodak F-13.
Field-independent propagation in an infinite plane using a radial Fourier
integral. Discrete convolution is verified separately by spatial_test.cpp.
"""
from pathlib import Path
import numpy as np
from scipy.special import j0
from scipy.optimize import least_squares

def fit(f,y,verbose=False):
    # Radial continuum counterpart of return_light.inc. Kodak F-13 (March
    # 2000) lists 4-mil ESTAR for 135-36 HIE, 7-mil only for sheet HSI.
    # The index, angular falloff and scattering width are effective values.
    d=.1016
    th=(np.arange(2048)+.5)*np.arctan(14*np.tan(np.arcsin(1/1.48)))/2048
    s=np.sin(th); c=np.cos(th); n=1.48
    transmitted=np.sqrt(np.maximum(0,1-(n*s)**2))
    fresnel=.5*(((n*c-transmitted)/(n*c+transmitted))**2+((n*transmitted-c)/(n*transmitted+c))**2)
    ring=j0(2*np.pi*f[:,None]*(2*d*np.tan(th)))
    scatter=np.exp(-2*(np.pi*.012*f)**2)
    def model(p):
        mix,inner,outer,weight,adj,h,lobe,plate=p
        g=lambda x:np.exp(-2*(np.pi*x*.001*f)**2)
        direct=(mix*g(inner)+(1-mix)*g(outer))*(1+weight*(1-g(adj)))
        angular=(fresnel+plate*(1-fresnel)**2/(1-plate*fresnel))*s*c**lobe
        return (1-h)*direct+h*scatter*(ring@(angular/angular.sum()))
    prior=np.array([.56,3.6,10.68,.032,74.72,.23,2,.5])
    scale=np.array([.30,2,5,.12,38,.09,1.5,.3])
    # One smoothed plot cannot identify each component independently. Penalize
    # poorly constrained departures from the prior at ~1% modulation.
    fun=lambda p:np.r_[model(p)-y,.012*(p-prior)/scale]
    p=least_squares(fun,prior,bounds=([.1,1,4,0,10,.13,0,.1],[.9,7,23,.4,180,.4,6,.95]),ftol=1e-12).x
    if verbose:
        for q in [prior,p]:
            err=model(q)-y
            print('HIE returned + direct',q,'RMSE',np.mean(err**2)**.5,'peak',max(abs(err)))
    return p
if __name__=='__main__':
    a=np.loadtxt(Path(__file__).with_name('mtf.csv'),delimiter=',')
    fit(a[:,0],a[:,-1],True)
