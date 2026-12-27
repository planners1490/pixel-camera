"""Recover a nonnegative common spectral shape, integrating it through each stock."""
import numpy as np
from spectra import (sunlight,lamp,surfaces,sun,bb,observer,T,S,grid,norm,fit)
from scipy.spatial.distance import cdist
from scipy.special import softmax
from scipy.optimize import nnls
def irradiances(tungsten):
    ref=lamp if tungsten else sunlight
    s,_=surfaces()
    # Physical mixtures of each material with a few illuminant families.
    lights=[sunlight,lamp,sun('D50'),bb(2400),sun('D75'),bb(4200)]
    incoming=np.vstack([(s*source)/ref for source in lights])
    return incoming
def response(t):
    ref=lamp if t else sunlight
    M=observer*ref[:,None]
    W=(T if t else S)*ref[:,None]
    return M/M.sum(0), W/W.sum(0)
def solve(t,sigma=.040,ridge=.015):
    M,W=response(t)
    prior=irradiances(t)
    gr=grid()
    gr=np.maximum(gr,0)
    x=prior@M
    prior/=x.sum(1,keepdims=True)
    u=norm(x); v=norm(gr)
    allmeans=[];allconf=[]
    for offset in range(0,len(v),120):
        chunk=v[offset:offset+120]
        ds=cdist(chunk,u,'sqeuclidean')/(2*sigma**2)
        weights=softmax(-ds,axis=1)
        allconf.append(np.exp(-np.maximum(0,ds.min(1)-1)*.5))
        # Multivariate local linear estimate of the full spectrum on the chromaticity plane.
        c=(u[None,:,:2]-chunk[:,None,:2])/sigma
        B=np.concatenate([np.ones((*c.shape[:2],1)),c],axis=-1)
        wb=B.transpose(0,2,1)*weights[:,None,:]
        mat=wb@B+np.diag([1e-9,ridge,ridge])
        row=np.linalg.inv(mat)[:,0:1,:]@wb
        allmeans.append(row[:,0,:]@prior)
    mu=np.vstack(allmeans)
    cf=np.hstack(allconf)[:,None]
    # Preserve the equal-energy diffuser exactly under the reference illuminant.
    white=np.linalg.norm((v-1/3),axis=1)[:,None]
    mu-=(mu[-1]-1/3)*np.exp(-.5*(white/.065)**2)
    # A constrained projection to feasible spectra for the camera space.
    D=np.diff(np.eye(len(M)),axis=0)
    A=np.vstack([M.T,.002*np.eye(len(M)),.003*D])
    out=[]
    for a,b,f in zip(mu,v,cf):
        m=f*a+(1-f)/3
        s,_=nnls(A,np.r_[b,.002*m,.003*D@m])
        out.append(s)
    return np.asarray(out)*gr.sum(1,keepdims=True)

def build():
    # A daylight scene uses one recovered spectrum for Gold, HIE visible and K-14.
    bands={}
    for t in (False,True):
        spectra=solve(t,.040)
        M,W=response(t)
        assert np.max(abs(spectra[-1]-1))<.0001
        print('projection',t,np.round(np.percentile(abs(spectra@M-grid()),[50,95,99,100]),7))
        a=spectra@W
        if t:bands['lamp']=a
        else:bands['day']=a[:,:4];bands['slide']=a[:,4:]
    np.savez_compressed(fit/'spectral_prior.npz',**bands)

if __name__=='__main__':build()
