"""Host render and color conversion for the development and validation reports."""
import numpy as np,cv2 as cv,sys
from pathlib import Path
from probe import Model
cv.setNumThreads(2)
work=Path('.lab/work')
to709=np.array([[1.660491,-.587641,-.072850],[-.124550,1.132900,-.008349],[-.018151,-.100579,1.118730]],'f')
p3to709=np.array([[1.22494,-.22494,0],[-.042057,1.042057,0],[-.01964,-.07864,1.09828]],'f')
def encode(x):
    x=x.clip(0,1)
    return np.uint8(np.rint(255*np.where(x<.0031308,12.92*x,1.055*x**(1/2.4)-.055)))
def input_rgb(name):
    if name.isdigit():return np.load(work/f'paired{name}.npz')['rgb']
    with open(f'/tmp/{name}.rgb','rb') as f:
        w,h=np.fromfile(f,'<i4',count=2)
        rgb=np.fromfile(f,'<f4').reshape(h,w,3)
    return rgb
def resize(a,width):
    return cv.resize(a,(width,round(width*a.shape[0]/a.shape[1])),interpolation=cv.INTER_AREA)
def render_stock(model,stock,rgb,**kw):
    p=model.render(stock,rgb,**kw)
    return encode(p@p3to709.T)
def quick(name,i,limit=1050):
    scene=resize(input_rgb(name),limit)
    versions=[Model(x)for x in ['base','new']]
    gain=versions[0].gain(i,scene)
    result=[encode(gain*(scene@to709.T))]
    for m in versions:
        result.append(render_stock(m,i,scene))
    a=np.column_stack([resize(im,336) for im in result])
    cv.imwrite(str(work/f'quick-{name}-{i}.png'),a[:,:,::-1])
    return a
if __name__=='__main__':
    for name in sys.argv[1:]:
        for stock in ([0]if name.isdigit()else [0,1,2,3]):quick(name,stock)
