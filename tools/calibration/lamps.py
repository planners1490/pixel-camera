"""Measure radial display-referred red fringes of isolated near-white sources.
Scene radiation, push/pull, scan tone mapping and crops are unknown. Report
comparison bands, never infer illuminance or a unique PSF from a JPEG.
"""
from pathlib import Path
import numpy as np,cv2 as cv
from scipy.ndimage import median_filter
cv.setNumThreads(2)
root=Path('.lab/data'); work=Path('.lab/work')
radii=np.arange(0,1.241,.02,dtype='f')
def components(rgb):
    h,w=rgb.shape[:2]
    ppm=max(w,h)/36.
    # Two colour channels must be bright. Hot red highlights alone do not count.
    g=rgb[:,:,1]
    a=np.minimum(g,rgb[:,:,0]*1.22)
    count,labels,stats,centres=cv.connectedComponentsWithStats(np.uint8(a>.76))
    theta=np.arange(72,dtype='f')*np.float32(np.pi/36)
    rx=ppm*radii[:,None]*np.cos(theta);ry=ppm*radii[:,None]*np.sin(theta)
    for k in range(1,count):
        x,y,bw,bh,area=stats[k]
        cx,cy=centres[k]
        r=np.sqrt(area/np.pi)/ppm
        if r>.33 or area<2 or max(bw,bh)>4.8*r*ppm: continue
        if min(cx,cy,w-cx,h-cy)<1.3*ppm:continue
        if area/(bw*bh)<.39:continue
        p=cv.remap(rgb,rx+np.float32(cx),ry+np.float32(cy),cv.INTER_LINEAR)
        if p[0,:,1].mean()<.69:continue
        # Discard directions crossing another lamp or a strongly lit object.
        ok=(np.quantile(p[radii>.68,:,1],.80,axis=0)<.34)&(p[radii>r+.21,:,1].max(0)<.60)
        if ok.mean()<.46:continue
        rgbp=np.median(p[:,ok,:],axis=1)
        yield cx,cy,r,rgbp,ok.mean()
def metric(rgbp,r):
    bg=np.median(rgbp[radii>1.03],axis=0)
    rg=rgbp[:,0]-rgbp[:,1]-(bg[0]-bg[1])
    rg=median_filter(rg,3,mode='nearest')
    start=int(round(r/.02))
    j=rg[start:start+19].argmax()+start
    peak=rg[j]
    after=np.flatnonzero(rg[j:]<=.5*peak)
    if not len(after):return [peak,np.nan,np.nan,np.nan]
    ix=j+after[0]
    w=radii[ix]-.02*(.5*peak-rg[ix])/max(1e-6,rg[ix-1]-rg[ix])
    return [peak,radii[j]-r,w-r,max(0,w-radii[j])]
def record(sources):
    rows=[]
    for f in sources:
        rgb=cv.imread(str(f),cv.IMREAD_COLOR)[:,:,::-1].astype('f')/255.
        for x,y,r,p,per in components(rgb):
            score=metric(p,r)
            rows.append((f.name,x,y,r,per,*score,p))
    return rows
def summarize(rows):
    if not rows:return
    vals=np.array([i[3:-1]for i in rows])
    print('n,frames',len(rows),len(set(x[0] for x in rows)))
    print('r,coverage,peak,distance to peak,half from edge,half from peak')
    print(np.round(np.nanpercentile(vals,[25,50,75],axis=0),4))
    print('profile',np.round(np.median([i[-1][:,0]-i[-1][:,1]for i in rows],axis=0)[::5],3))
if __name__=='__main__':
    files=sorted(root.glob('*800-*.jpg'))
    rows=record(files)
    print('all',len(files)); summarize(rows)
    obs=[z for z in rows if z[5]>.07 and np.isfinite(z[7])]
    print('strong halo');summarize(obs)
    for group in ['scenes','lab']:
        print(group);summarize([r for r in obs if r[0].startswith(group)])
    import csv
    with (work/'lamps.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['file','x','y','radius_mm','coverage','peak_rg','peak_radius_mm_from_edge','half_mm_from_edge','half_mm_from_peak'])
        writer.writerows([z[:-1]for z in rows])
    np.save(work/'profiles.npy',np.stack([z[-1] for z in rows]))
