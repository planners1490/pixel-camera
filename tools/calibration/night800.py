"""Secondary 800T comparison in nighttime scenes. Subjects identified on
public previews. Geometric selection uses the two originals only. Exposure
of the negative, lab white balance and tone scale are unknown. Never use
these scores as a measurement of the film spectral model in isolation.
"""
from paired800 import *
from register import local
choices=[[45,46],[44],[43],[42],[40,41],[36,37,38,39],[34,35],[33]]
cv.setRNGSeed(5858546)
def detail(img):
    g=cv.cvtColor(img,cv.COLOR_RGB2GRAY).astype('f')/255
    return local(np.sqrt(g))
def choose(n):
    # Scores are inliers to a homography of *preview* features, not colours.
    def feature(group,k):
        v=cv.imread(str(data/f'{group}{k}.jpg'))
        return cv.SIFT_create(4500,contrastThreshold=.02).detectAndCompute(detail(v[:,:,::-1]),None)
    a,da=feature('film',n)
    stats=[]
    for k in choices[n]:
        b,db=feature('digital',k)
        pts=[m for m,g in cv.BFMatcher().knnMatch(da,db,k=2)if m.distance<.81*g.distance] if da is not None and db is not None and len(db)>=2 else []
        size=0
        if len(pts)>=4:
            q,p=[np.float32(z) for z in zip(*[(a[e.queryIdx].pt,b[e.trainIdx].pt)for e in pts])]
            H,ok=cv.findHomography(q,p,cv.RANSAC,3.)
            if ok is not None:size=ok.sum()
        stats.append((int(size),k))
    print('preview matches',n,stats,flush=True)
    return max(stats)[1]
def locations(raw,scan):
    def extract(z):return cv.SIFT_create(12000,contrastThreshold=.013).detectAndCompute(z,None)
    inp=detail(raw);output=detail(scan)
    a,da=extract(inp);b,db=extract(output)
    if da is None or db is None or len(db)<2:return None
    pts=[m for m,g in cv.BFMatcher().knnMatch(da,db,k=2) if m.distance<.79*g.distance]
    if len(pts)<12:return None
    q,p=[np.float32(z) for z in zip(*[(a[e.queryIdx].pt,b[e.trainIdx].pt)for e in pts])]
    H,ok=cv.findHomography(q,p,cv.RANSAC,4.,maxIters=10000)
    if H is None or ok.sum()<12:return None
    h,w=inp.shape
    hull=cv.convexHull(q[ok.ravel()>0])
    area=cv.contourArea(hull)/(h*w)
    print('homography inliers',ok.sum(),len(q),'area',area,flush=True)
    if area<.035:return None
    mask=np.zeros((h,w),'uint8')
    cv.fillConvexPoly(mask,np.int32(hull),1)
    warp=lambda s:cv.warpPerspective(s,H,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    aligned=warp(output)
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(1)
    f=flow.calc(inp,aligned,None)
    b=flow.calc(aligned,inp,None)
    xy=np.indices((h,w),dtype='f')[::-1].transpose(1,2,0)+f
    remap=lambda v:cv.remap(v,xy,None,cv.INTER_LINEAR)
    target=remap(warp(scan))
    valid=(mask>0)&(remap(warp(np.ones(output.shape,'f')))>.99)
    valid&=(np.linalg.norm(f+remap(b),axis=2)<1.5)&(np.linalg.norm(f,axis=2)<65)
    valid&=cv.blur(abs(inp.astype('f')-remap(aligned)),(17,17))<30
    valid&=(target.max(2)<251)&(target.mean(2)>10)
    valid&=(raw.max(2)<253)&(raw.mean(2)>7)
    pos=(cv.blur(valid.astype('f'),(17,17))>.90)[8:-8:17,8:-8:17]
    if pos.sum()<30:return None
    return target,pos,int(ok.sum()),float(area)
def check(n):
    k=choose(n)
    scene,ev,uv=digital(469+k)
    # Homography fit uses the embedded camera JPEG, never a simulated frame.
    with rawpy.imread(str(data/f'P1480{469+k}.RW2')) as f:
        try:
            thumb=f.extract_thumb().data
            if isinstance(thumb,bytes):thumb=np.array(Image.open(io.BytesIO(thumb)).convert('RGB'))
        except (rawpy.LibRawNoThumbnailError,rawpy.LibRawUnsupportedThumbnailError):
            print('G81',469+k,'LibRaw registration preview',flush=True)
            thumb=f.postprocess(half_size=True,use_camera_wb=True,user_flip=0,output_bps=8)
        raw=cv.resize(thumb,(1296,round(1296*scene.shape[0]/scene.shape[1])),interpolation=cv.INTER_AREA)
    scan=resize(readfilm(n),1440)
    ret=locations(raw,scan)
    if ret is None:return {'scan':n,'raw':469+k,'status':'insufficient geometric correspondence'}
    target,pos,count,area=ret
    h,w=raw.shape[:2]
    def at(x):
        return cv.blur(cv.resize(x,(w,h),interpolation=cv.INTER_AREA),(17,17))[8:-8:17,8:-8:17][pos]
    ref=at(linear(target/255.).astype('f'))
    reduced=resize(scene,648)
    result={'scan':n,'raw':469+k,'status':'matched','tiles':len(ref),'inliers':count,'area':area}
    retained=[ref]
    for version in ('base','new'):
        model=Model(version)
        def render(s,delta):
            y=model.render(1,s,grain=0,sd=0,ev100=ev,uv=uv,ev=delta)
            return at((y@p3to709.T).clip(0,1))
        def loss(delta):
            f=lambda a:np.log2(a@sRGB[1]+.002)
            return np.mean(abs(f(render(reduced,delta))-f(ref)))
        opt=float(minimize_scalar(loss,bounds=(-4,4),method='bounded',options={'xatol':.008}).x)
        result[version]={'EV':opt}
        for key,v in [('direct',0),('aligned',opt)]:
            p=render(scene,v)
            retained.append(p)
            stats,de=score(ref,p)
            result[version][key]=stats.tolist()
            print(n,key,version,'n',len(ref),'ev %.3f'%v,'mean,median,p90 dE00',stats[:3].round(3),flush=True)
    np.savez(cache/f'night{n}.npz',measurements=np.stack(retained))
    return result
if __name__=='__main__':
    assert sys.argv[1]=='final'
    for n in range(8):
        dest=cache/f'night{n}.json'
        if dest.exists():continue
        result=check(n)
        dest.write_text(json.dumps(result,indent=1))
        print('done',n,result['status'],flush=True)
