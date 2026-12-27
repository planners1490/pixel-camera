"""Pair a digital capture with a mirrored negative. No predicted film output enters alignment."""
from gold import *
cv.setRNGSeed(103)
def local(im):
    blur=cv.GaussianBlur(im,(0,0),1)
    diff=blur-cv.GaussianBlur(blur,(0,0),10)
    return np.uint8(np.clip(128+42*diff/(.014+cv.GaussianBlur(np.abs(diff),(0,0),12)),0,255))
def register(n):
    H,W=1080,1620
    resize=lambda a:cv.resize(a,(W,H),interpolation=cv.INTER_AREA)
    rgb=resize(np.load(work/f'rgb{n}.npy'))
    d=[]
    for k in range(3):
        raw=np.load(work/f'scan{n}_{k}.npy')
        base=np.median(np.r_[raw[150:-150,12:44].ravel(),raw[150:-150,-36:-10].ravel(),raw[10:27,300:-300].ravel()])
        t=resize(raw)/base
        d.append(-np.log10(np.maximum(.0001,t[:,::-1])))
    # Fixed stage for all three LEDs. Estimate any movement from surface features.
    for k in (0,2):
        region=np.s_[80:-80,95:-95]
        delta,score=cv.phaseCorrelate(local(d[1])[region].astype('f'),local(d[k])[region].astype('f'))
        if np.linalg.norm(delta)<8 and score>.1:
            d[k]=cv.warpAffine(d[k],np.float32([[1,0,-delta[0]],[0,1,-delta[1]]]),(W,H))
        print(n,k,'scan offset',np.round(delta,3),'confidence',round(score,2))
    d=np.stack(d,2)
    dig=local(.56*np.log10(.002+rgb[:,:,1]))
    neg=local(d[:,:,1])
    sift=cv.SIFT_create(12000,contrastThreshold=.025)
    kp1,dd1=sift.detectAndCompute(dig,None)
    kp2,dd2=sift.detectAndCompute(neg,None)
    pairs=cv.BFMatcher().knnMatch(dd1,dd2,k=2)
    good=[p for p,q in pairs if p.distance<.80*q.distance]
    a,b=[np.float32(z) for z in zip(*[(kp1[p.queryIdx].pt,kp2[p.trainIdx].pt)for p in good])]
    mat,valid=cv.estimateAffinePartial2D(a,b,method=cv.RANSAC,ransacReprojThreshold=6,maxIters=10000)
    assert valid.sum()>=8,(n,len(good),valid.sum())
    print(n,'inliers',valid.sum(),len(good),mat)
    align=lambda im:cv.warpAffine(im,mat,(W,H),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
    warped=align(neg)
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(1)
    f=flow.calc(dig,warped,None)
    b=flow.calc(warped,dig,None)
    # Auxiliary mapping for native-resolution edge analysis (not a colour fit).
    np.savez(work/f'geometry{n}.npz',mat=mat,forward=f,backward=b)
    xy=np.indices((H,W),dtype='f')[::-1].transpose(1,2,0)+f
    remap=lambda im:cv.remap(im,xy,None,cv.INTER_LINEAR)
    residual=np.linalg.norm(f+remap(b),axis=2)
    yy,xx=np.indices((H,W))
    border=np.float32((xx>85)&(xx<W-95)&(yy>70)&(yy<H-80))
    valid=(remap(align(border))>.99)&(residual<1.5)&(np.linalg.norm(f,axis=2)<80)
    # Compare structural agreement after alignment. Flat patches are retained.
    pair=remap(align(d))
    e=cv.blur(np.abs(dig.astype('f')-remap(warped)),(17,17))
    valid&=(e<32)&(rgb.max(2)<.98)&(rgb.min(2)>.0005)&(pair.min(2)>-.02)
    # Reject moving boundaries, speculars and highly textured patches, then average in 17px blocks.
    Y=rgb@np.array([.2627,.678,.0593],'f')
    smooth=cv.blur(Y,(17,17))
    contrast=np.sqrt(np.maximum(cv.blur(Y*Y,(17,17))-smooth*smooth,0))/(smooth+.001)
    valid=(cv.blur(valid.astype('f'),(17,17))>.92)&(contrast<.23)
    tile=np.s_[8::17,8::17]
    vals=valid[tile]
    at=lambda img:cv.blur(img,(17,17))[tile][vals]
    spots=np.column_stack([xx[tile][vals],yy[tile][vals],at(rgb),at(pair)])
    np.save(work/f'tiles{n}.npy',spots)
    print(n,'valid',len(spots),np.mean(valid),'median levels',np.round(np.median(spots[:,2:],0),3))
    preview=np.stack([dig,remap(warped),dig],2)
    preview[~valid]//=2
    cv.imwrite(str(work/f'reg{n}.png'),cv.resize(preview,(810,540),interpolation=cv.INTER_AREA))
    np.savez(work/f'paired{n}.npz',rgb=rgb,D=pair,valid=valid)
if __name__=='__main__':
    for n in sys.argv[1:]:register(n)
