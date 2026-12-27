"""Compare band-limited structure of 800T positive scans and native print.
The scan adds its own optics, contrast and grain reduction. Treat coherent
band ratios as guidance only, not direct density or a measurement of sigma.
"""
from paired800 import *
import os
from scipy.fft import rfft2
def band_summary(im,side=128):
    N=side
    h,w=im.shape[:2]
    W=np.outer(np.hanning(N),np.hanning(N)).astype('f')
    f=np.hypot(np.fft.fftfreq(N)[:,None],np.fft.rfftfreq(N)[None,:])*w/36
    sel=(f>=8)&(f<35)
    bands=[(2,6),(6,12),(12,18),(18,24),(24,30),(30,36),(36,42),(42,48),(48,60),(60,72)]
    mask=np.stack([((f>=lo)&(f<hi)) for lo,hi in bands])
    norm=(W**2).sum()*N*N
    ans=[]
    for j in range(0,h-N+1,N):
        tiles=im[j:j+N,:w//N*N].reshape(N,-1,N,3).transpose(1,0,2,3).astype('f')/255
        mean=tiles.mean((1,2))
        tone=mean@[.2126,.7152,.0722]
        # Variance of the low-frequency content (block means).
        blur=tiles.reshape(len(tiles),8,N//8,8,N//8,3).mean((2,4))
        sd=blur.std((1,2)).max(1)
        ok=(tone>.12)&(tone<.9)&(sd<.026)&(np.ptp(mean,axis=1)<.20)
        if not ok.any():continue
        a=tiles[ok]
        # Remove a plane before windowing the residual.
        y,x=np.mgrid[-1:1:complex(N),-1:1:complex(N)].astype('f')
        base=mean[ok,None,None,:].copy()
        a-=base
        for p in [x,y]:a-=p[None,:,:,None]*((p[None,:,:,None]*a).sum((1,2))/(p*p).sum())[:,None,None]
        z=rfft2(a*W[None,:,:,None],axes=(1,2))
        c=z[:,sel]
        mat=np.real(c.transpose(0,2,1)@np.conj(c))*2/norm
        sig=np.sqrt(mat.diagonal(axis1=1,axis2=2))
        corr=mat/np.maximum(1e-14,sig[:,:,None]*sig[:,None,:])
        y=z@np.float32([.2126,.7152,.0722])
        power=np.abs(y)**2
        ps=power.reshape(len(z),-1)@mask.reshape(len(mask),-1).T/norm*2
        fcen=np.arange(9,48,6)
        colors=(np.abs(z)**2).reshape(len(z),-1,3).transpose(0,2,1)@mask[1:8].reshape(7,-1).T
        slopes=np.polyfit(fcen**2,np.log((colors/fcen).reshape(-1,7).T),1)[0]
        sigmas=np.sqrt(np.maximum(0,-slopes)).reshape(-1,3)*1.e3/(2*np.pi)
        tile=np.c_[tone[ok],sd[ok],mean[ok],sig,corr[:,0,1],corr[:,0,2],corr[:,1,2],np.sqrt(ps),sigmas]
        ans.extend(tile)
    return np.array(ans)
def scan():
    acc=[]
    for i in [17,18,19,20,24,29,34]:
        a=band_summary(readfilm(i))
        if len(a):acc.extend(np.c_[np.full(len(a),i),a])
        print('scan',i,'neutral flat tiles',len(a),flush=True)
    return np.asarray(acc)
def synthetic(name):
    os.environ['FIXGAIN']='1'
    model=Model(name)
    a=np.ones((128*10,5456,3),'f')
    for j,ev in enumerate(np.arange(-2.5,2.5,.5)):
        a[j*128:(j+1)*128]*=.18*2**ev
    # Individual flat frames avoid selecting patches from step transitions.
    parts=[]
    for i in range(10):
        u=np.pad(a[i*128:(i+1)*128],((32,32),(0,0),(0,0)),mode='edge')
        rgb=encode(model.render(1,u,grain=1,sd=0,seed=480+i,halation=0)@p3to709.T)
        parts.append(rgb[32:-32])
    b=band_summary(np.vstack(parts))
    return np.c_[np.zeros(len(b)),b]
def summary(a):
    for lo in [.12,.30,.5,.7]:
        rows=a[(a[:,1]>=lo)&(a[:,1]<(lo+.2 if lo>.12 else .30))]
        if not len(rows):continue
        v=np.median(rows,0)
        print('tone %.3f n %d'%(v[1],len(rows)),'RGB RMS x1k',(1000*v[6:9]).round(1),'corr',v[9:12].round(2),'Y rms x1k',(1000*v[12:22]).round(1),flush=True)
if __name__=='__main__':
    for name in sys.argv[1:] or ['scans','base','new']:
        print(name,flush=True)
        v=scan()if name=='scans' else synthetic(name)
        np.savetxt(cache/(name+'-noise.csv'),v,delimiter=',',fmt='%.7g',header='scan,tone,sd,r,g,b,RSD,GSD,BSD,RG,RB,GB,f2,f6,f12,f18,f24,f30,f36,f42,f48,f60,sigma_r,sigma_g,sigma_b')
        summary(v)
