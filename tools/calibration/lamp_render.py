"""Synthetic 35 mm source ladder for PSF validation. FIXGAIN only in host process."""
from lamps import *
import os,sys,csv
from probe import Model
from pictures import p3to709,encode
levels=np.arange(3,14.1,1)
sizes=np.array([.045,.065,.085,.11,.14,.18,.225])
def target(w=2400,white=(1,1,1),background=.005):
    ppm=w/36
    h=int(21*ppm)
    image=np.full((h,w,3),background,'f')
    centers=[]
    for yi,r in enumerate(sizes):
        for xi,ev in enumerate(levels):
            x=round((1.5+3*xi)*ppm)
            y=round((1.5+3*yi)*ppm)
            b=int(np.ceil(r*ppm))+2
            gy,gx=np.mgrid[-b:b+1,-b:b+1]
            q=np.clip(r*ppm+.5-np.hypot(gx,gy),0,1)[:,:,None]
            image[y-b:y+b+1,x-b:x+b+1]+=q*(.18*2**ev*np.array(white)-background)
            centers.append((x,y,ev,r))
    return image,centers
def simulate(name='new',halo=1,w=2400,save=False,white=(1,1,1),background=.005):
    os.environ['FIXGAIN']='1'
    image,_=target(w,white,background)
    m=Model(name)
    lin=m.render(1,image,grain=0,halation=halo,sd=0)@p3to709.T
    encoded=encode(lin)
    # Compare at the sampling density of the 800 px scans.
    small=cv.resize(encoded,(800,467),interpolation=cv.INTER_AREA)
    if save:cv.imwrite(str(work/(name+'-lamps.png')),small[:,:,::-1])
    rows=[]
    for x,y,r,p,coverage in components(small.astype('f')/255):
        ev=int(round((x+.5)/800*12-.5))+3
        size=sizes[int(round((y+.5)/467*7-.5))]
        rows.append((str(ev),size,x,r,coverage,*metric(p,r),p))
    return rows
def neutral(z):
    p=z[-1]
    return p[0].min()>.66 and z[4]>.66 and np.max(p[-8:].mean(0))<.34
def compare(name,rows):
    print(name,flush=True)
    groups=[rows,[r for r in rows if neutral(r)],[r for r in rows if neutral(r) and r[5]>.07 and np.isfinite(r[7])]]
    for g in groups:
        if not g:continue
        y=np.array([z[3:9] for z in g])[:,[0,2,3,4,5]]
        print('n',len(g),'med',np.nanmedian(y,0).round(3),'q25,75',np.nanpercentile(y,[25,75],axis=0).round(3).ravel(),flush=True)
    return groups[-1]
def measured():
    with open(work/'lamps.csv') as f:
        data=list(csv.reader(f))[1:]
    profiles=np.load(work/'profiles.npy')
    return [(r[0],*map(float,r[1:]),p)for r,p in zip(data,profiles)]
if __name__=='__main__':
    obs=compare('actual',measured())
    print('photos with selected sources',len(set(r[0] for r in obs)))
    for name in sys.argv[1:] or ['base','new']:
        rows=simulate(name,save=True)
        compare(name,rows)
        for i in [5,7,9,11,13]:
            z=[r[3:9]for r in rows if int(r[0])==i]
            if z:print(i,len(z),np.nanmedian(z,axis=0).round(3))
