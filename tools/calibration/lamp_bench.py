"""Measure CS-413 extended sources using a green-channel edge reference.
The fixture, lens, exposure and scanner are different from the synthetic
experiment. Only report the shape relative to the green edge. Do not infer
a material constant or the flux of a saturated emitter from a TIFF.
"""
from paired800 import *
from scipy.ndimage import gaussian_filter1d
import os
optics=work/'lamp_bench'
optics.mkdir(exist_ok=True)
# x-coordinate on a 2304-pixel inspection image. y is near the midpoint.
seeds=[984,975,1015,1002,1030,1078,1085,1097,1104]
def radial(a,x,y,ppm,r,raw=False):
    angles=np.arange(-180,180,.5)
    # Exclude the support under the source and horizontal flare streak.
    keep=(np.abs(angles)>15)&(np.abs(angles)<165)&(np.abs(angles-90)>33)
    ang=np.radians(angles[keep])
    # Estimate the disk in green, without use of the red return.
    ux,uy=np.cos(ang)[:,None],np.sin(ang)[:,None]
    def rays(x,y,radii):
        xy=np.stack([x+ux*radii*ppm,y+uy*radii*ppm],-1).astype('f')
        return cv.remap(a,xy,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE).astype('f')
    def locate(x,y,rr):
        dist=np.arange(max(.1,rr-.35),rr+.38,.005)
        g=gaussian_filter1d(rays(x,y,dist)[...,1],2,axis=1)
        midpoint=(np.median(g[:,:16],1)+np.median(g[:,-16:],1))*.5
        # Last outward transition with significant contrast.
        s=dist[np.argmax((g>midpoint[:,None])*dist[None,:],1)]
        b=(s>dist[0]+.03)&(s<dist[-1]-.03)
        b&=g[:,:16].mean(1)-g[:,-16:].mean(1)>(.025 if raw else .18)
        return s,b
    for _ in range(3):
        e,b=locate(x,y,r)
        basis=np.c_[ux,uy,np.ones(len(e))]
        z=np.linalg.lstsq(basis[b],e[b],rcond=None)[0]
        for i in range(2):
            use=b&(abs(basis@z-e)<.095)
            z=np.linalg.lstsq(basis[use],e[use],rcond=None)[0]
        x+=z[0]*ppm;y+=z[1]*ppm;r=z[2]
    e,b=locate(x,y,r)
    sel=b&(np.abs(e-r)<.105)
    assert sel.mean()>.28,(r,sel.mean())
    # Work in the scanner's sRGB encoding to compare observed fringe shapes.
    # Never use these data as scene radiance.
    d=np.arange(-60,151)*.005
    vals=rays(x,y,e[:,None]+d)[sel]
    profile=np.median(vals,0)
    rgb=gaussian_filter1d(profile,1.8,axis=0)
    z=rgb[:,0]-rgb[:,1]
    z-=np.median(z[-25:])
    peak=np.argmax(np.where((d>-.05)&(d<.35),z,-10))
    half=np.where((d>d[peak])&(z<.5*z[peak]))[0]
    tail=d[half[0]] if len(half) else np.nan
    integral=np.trapezoid(np.maximum(0,z[60:]),x=d[60:])
    return [r,sel.mean(),z[peak],d[peak],tail,integral],np.c_[d,rgb,z]

def measured():
    rows=[];profiles=[]
    for n,x in enumerate(seeds,8):
        s=readfilm(n)
        h,w=s.shape[:2]
        cx=round(x*w/2304)
        cy=h//2
        stats,p=radial(s[cy-550:cy+550,cx-550:cx+550].astype('f')/255,550,550,w/36,.978)
        rows.append([n,*stats]);profiles.append(p)
        print(n,np.round(stats,4),flush=True)
    np.save(optics/'scans.npy',np.stack(profiles))
    np.savetxt(optics/'scanner.csv',np.stack(rows),delimiter=',',header='frame,g_radius_mm,fraction,R_minus_G,peak_mm,outer_half_mm,integral',fmt='%.7g')

def raw_meter():
    rows=[]
    for i in range(493,502):
        with rawpy.imread(str(data/f'P1480{i}.RW2'))as f:
            mosaic=f.raw_image_visible.copy()
            a=np.stack([mosaic[1::2,1::2],.5*(mosaic[1::2,::2]+mosaic[::2,1::2]),mosaic[::2,::2]],-1)
            u=(a[640:1080,930:1370].astype('f')-f.black_level_per_channel[0])/(f.white_level-f.black_level_per_channel[0])
        y,x=np.mgrid[:440,:440]
        r=np.hypot(x-222,y-217)
        p=np.median(u[(r>160)&(r<200)],0)
        peak=np.mean(u[r<35]>.989,axis=0)
        band=u[(r>82)&(r<135),1]-p[1]
        high=np.percentile(band,[10,50,90,99])
        rows.append([i,[16,8,4][(i-493)//3],*peak,*high])
        print('digital',i,'core clipping',peak.round(3),'external',high.round(6))
    np.savetxt(optics/'camera.csv',rows,delimiter=',',header='RW2,f,clipped_r,g,b,outside_p10,p50,p90,p99',fmt='%.7g')
if __name__=='__main__':measured();raw_meter()

def bench(name,ppm=144,color=(1,1,1),r=.945,background=.002,soft=.007):
    # 9 emitters, equal geometry, 2..10 EV over the grey card.
    os.environ['FIXGAIN']='1'
    w,h=36*ppm,4*ppm
    yy,xx=np.mgrid[:h,:4*ppm]
    radius=np.hypot(xx-2*ppm,yy-2*ppm)/ppm
    cov=np.clip(.5+(r-radius)*ppm,0,1).astype('f')
    if soft>0:cov=cv.GaussianBlur(cov,(0,0),soft*ppm)
    ladder=np.arange(2,11)
    ss=np.concatenate([(background+cov[:,:,None]*(.18*2**ev*np.array(color)-background)).astype('f')for ev in ladder],1)
    p=Model(name).render(1,ss,grain=0,sd=0)
    rgb=encode(p@p3to709.T).astype('f')/255
    rows=[];profiles=[]
    for j,ev in enumerate(ladder):
        try:s,q=radial(rgb,(4*j+2)*ppm,2*ppm,ppm,r)
        except AssertionError:
            s=[np.nan]*6
            q=np.full((211,5),np.nan)
        rows.append([ev,*s]);profiles.append(q)
    return np.array(rows),np.stack(profiles)
def simulate():
    for name in ['base','new']:
        a,z=bench(name)
        np.savetxt(optics/f'{name}.csv',a,delimiter=',',header='EV,g_radius_mm,fraction,R_minus_G,peak_mm,outer_half_mm,integral',fmt='%.7g')
        np.save(optics/f'{name}.npy',z)
        print(name,a[:,[0,1,3,4,5,6]].round(3))
