"""Estimate combined scene-to-negative edge spread before display transforms.
This is NOT a direct MTF measurement of the stock. It includes film-camera
optics, focus, motion, scanning and sampling. Fit each edge on its own grid.
"""
from gold import *
from led import Led
from probe import Model
from measure import scanner
from scipy.special import erf
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
import os
cv.setNumThreads(3)
def measured(n):
    def load(k):
        raw=np.load(work/f'scan{n}_{k}.npy')
        base=np.median(np.r_[raw[150:-150,12:44].ravel(),raw[150:-150,-36:-10].ravel(),raw[10:27,300:-300].ravel()])
        return -np.log10(np.maximum(raw[:,::-1]/base,.001))
    return np.stack([load(k) for k in range(3)],axis=2)
def simulated(n):
    filename=work/f'prespread{n}.npy'
    if filename.exists(): return np.load(filename)
    led=Led(Path('app/src/main/cpp'))
    rgb=np.load(work/f'rgb{n}.npy')
    ev=json.loads((work/f'gold{n}.json').read_text())['new']['delta_EV']
    a=Model('new-exposed').render(0,rgb,ev=ev,grain=0,sd=0)
    v=led.amount(a.reshape(-1,3)).reshape(rgb.shape).astype('f')
    d=scanner(led,v)
    np.save(filename,d)
    return d
def lines(image):
    # Subpixel detector on a separate locator image; fit on raw samples below.
    smooth=cv.GaussianBlur(image[:,:,1],(0,0),1.)
    im=np.uint8(np.clip(smooth*198,0,255))
    lines=cv.createLineSegmentDetector(cv.LSD_REFINE_STD).detect(im)[0].reshape(-1,2,2)
    length=np.linalg.norm(lines[:,1]-lines[:,0],axis=1)
    return lines[length>35]
def fit(d,mid,tangent,extent,c,initial):
    # Gaussian CDF edge with small brightness slopes along each side.
    normal=np.array([-tangent[1],tangent[0]])
    k=int(extent)+13
    cx,cy=np.rint(mid).astype(int)
    h,w=d.shape[:2]
    if not(k<cx<w-k and k<cy<h-k):return
    y,x=np.ogrid[cy-k:cy+k+1,cx-k:cx+k+1]
    a=(x-mid[0])*tangent[0]+(y-mid[1])*tangent[1]
    b=(x-mid[0])*normal[0]+(y-mid[1])*normal[1]
    keep=(np.abs(a)<extent)&(np.abs(b)<11)
    Y=d[cy-k:cy+k+1,cx-k:cx+k+1,c][keep]
    a=a[keep];b=b[keep]
    l=np.median(Y[b<-6]);r=np.median(Y[b>6])
    if abs(r-l)<.17:return
    # Check that an edge, rather than a narrow isolated line, is present.
    if np.std(Y[b<-6])+np.std(Y[b>6])>.45*abs(r-l)+.035:return
    def model(q):
        left,delta,offset,slope,sigma,grad1,grad2=q
        z=(b-offset-slope*a)/(1.41421356*sigma)
        e=np.exp(-z*z)/np.sqrt(np.pi)
        v=.5+.5*erf(z)
        pred=left+grad1*a+v*(delta+(grad2-grad1)*a)
        g=-e*(delta+(grad2-grad1)*a)/(sigma*1.41421356)
        jac=np.column_stack([np.ones_like(a),v,g,g*a,g*z*1.41421356,a*(1-v),a*v])
        return pred-Y,jac
    out=least_squares(lambda q:model(q)[0],[l,r-l,0,0,1.3,0,0],jac=lambda q:model(q)[1],
        bounds=([-1,-2,-6,-.2,.18,-.01,-.01],[2,2,6,.2,5,.01,.01]),max_nfev=22,loss='soft_l1',f_scale=.045)
    q=out.x
    residual=np.median(abs(out.fun))
    if abs(q[1])<.18 or residual>.075*abs(q[1])+.014 or abs(q[3])>.14 or q[4]>4.5:return
    if initial and abs(q[2])>2.9:return
    return q[4]/np.sqrt(1+q[3]**2),q[1],residual,q[2],q[3]
def analyse(n):
    D=measured(n);P=simulated(n)
    g=np.load(work/f'geometry{n}.npz')
    b=g['backward'];mat=g['mat']
    h,w=D.shape[:2]
    tosmall=np.array([1620/w,1080/h])
    todig=np.array([P.shape[1]/1620,P.shape[0]/1080])
    rot=np.linalg.inv(mat[:,:2]);ratio=np.linalg.norm(rot[:,0])*todig[0]*tosmall[0]
    def digital(line):
        pos=(((line+.5)*tosmall-.5)-mat[:,2])@rot.T
        shift=np.column_stack([map_coordinates(b[:,:,i],pos[:,::-1].T,order=1)for i in range(2)])
        return (pos+shift+.5)*todig-.5
    def frame(x):
        d=x[1]-x[0];length=np.linalg.norm(d)
        return x.mean(0),d/length,min(length*.32,26)
    rows=[]
    for k,line in enumerate(lines(D)):
        mid,d,L=frame(line)
        if min(*mid,w-mid[0],h-mid[1])<150:continue
        a=digital(np.array([mid-L*d,mid+L*d]))
        center,t,L2=frame(a)
        if abs(t@(rot@d)*tosmall[0]*todig[0]/ratio)<.98:continue
        if np.linalg.norm(a[0]-a[1])<L*ratio*1.5: continue
        for c in (1,0,2):
            actual=fit(D,mid,d,L,c,True)
            if not actual:continue
            simulated_edge=fit(P,center,t,L*ratio,c,False)
            if not simulated_edge:continue
            if actual[1]*simulated_edge[1]<=0 or abs(np.log(abs(actual[1]/simulated_edge[1])))>.6:continue
            scale=36000/3360
            rows.append([n,k,c,*mid,actual[0]*scale,simulated_edge[0]*scale/ratio,*actual[1:],*simulated_edge[1:]])
    arr=np.array(rows)
    np.savetxt(work/f'edges{n}.csv',arr,delimiter=',',fmt='%.6g')
    print('frame',n,'paired',len(arr),flush=True)
    if len(arr)==0:return
    for c in range(3):
        a=arr[arr[:,2]==c]
        if not len(a):continue
        u,v=a[:,5:7].T
        r=u**2-v**2
        print('channel',c,len(a),'positive',np.mean(r>0).round(2),'p25/50/75 actual, digital, differential',np.round(np.percentile([u,v,np.sign(r)*np.sqrt(abs(r))],[25,50,75],axis=1),2))
if __name__=='__main__':
    for n in (13,17):analyse(n)
