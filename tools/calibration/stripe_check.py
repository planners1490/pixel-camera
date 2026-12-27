"""Verify identical exposure, noise and colour across shadow-denoising bands."""
from probe import Model
import numpy as np,os,sys
def main():
    m=Model('new')
    reference=Model(sys.argv[1]) if len(sys.argv)>1 else m
    rng=np.random.default_rng(3942)
    for w,h,rows in [(533,387,31),(903,605,121),(1933,1461,677)]:
        # Scale changes right across image boundaries and a clipped lamp.
        ramp=2**np.linspace(-11.,1.,w,dtype='f')[None,:,None]
        s=(rng.uniform(.3,1.5,(h,w,3)).astype('f')*ramp+rng.normal(0,.001,(h,w,3))).astype('f')
        s[rows-2:rows+2,w//2:w//2+9]+=np.array([10.,4.,.2])
        for k in range(4):
            os.environ['SHADOW_ROWS']=str(h)
            a=reference.render(k,s,ev100=6,uv=(.221,.498),flicker=True,sd=-1)
            os.environ['SHADOW_ROWS']=str(rows)
            b=m.render(k,s,ev100=6,uv=(.221,.498),flicker=True,sd=-1)
            delta=abs(a-b)
            near=np.concatenate([delta[i-2:i+3]for i in range(rows,h,rows)])
            print('frame',w,h,'stock',k,'rms %.8g, max %.8g, boundary %.8g'%(
                np.mean(delta**2)**.5,delta.max(),near.max()),flush=True)
            assert np.isfinite(b).all() and delta.max()<.00001
if __name__=='__main__':main()
