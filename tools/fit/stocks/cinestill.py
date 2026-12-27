"""Digitize the 21-step comparison published by the Brothers Wright (2020).
Input: unresized 1200x1200 graphic, Cs41 on left, Cs2 on right. The chart
references camera stops and a common log H. Pixel interpolation is not a
claim of extra measured steps. Use colour centroids, excluding the legend.
"""
from pathlib import Path
import numpy as np,sys
from PIL import Image
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression
root=Path(__file__).parent
def extract(image,x0,x1):
    ev=np.linspace(-8,8,129)
    x=np.arange(int(np.ceil(x0)),int(np.floor(x1))+1)
    y=np.arange(57,543)
    block=image[y[:,None],x]
    cols=[]
    for k in range(3):
        strength=block[:,:,k]-np.max(np.delete(block,k,axis=2),axis=2)
        weight=np.clip(strength-30,0,120)
        weight[(y[:,None]>425)&(x[None,:]>x0+300)]=0
        assert np.all(weight.sum(0)>0)
        center=(weight*y[:,None]).sum(0)/weight.sum(0)
        assert abs(np.diff(center)).max()<2.5
        # Average over a fraction of a stroke, then sample the plotted lines.
        den=(541.8-gaussian_filter1d(center,1.1,mode='nearest'))*(3.5/(541.8-57.35))
        den=np.interp(x0+(x1-x0)*(ev+8)/16,x,den)
        cols.append(isotonic_regression(den).x)
    return np.column_stack(cols)
def main(path):
    img=np.asarray(Image.open(path).convert('RGB'),float)
    assert img.shape==(1200,1200,3)
    a=extract(img,86.45,563.85)
    b=extract(img,666.05,1141.45)
    k=np.loadtxt(root/'density.csv',delimiter=',')
    ev=k[:,0]
    np.savetxt(root/'cs800.csv',np.column_stack([ev,a,b]),delimiter=',',fmt='%.8f',
        header='camera_stops,Cs41_800T_R_G_B,Cs2_800T_R_G_B')
    def gamma(v):return np.polyfit(ev[48:81]*np.log10(2),v[48:81],1)[0]
    for name,v in [('Cs41',a),('Cs2',b),('5219',k[:,4:7])]:
        print(name,'Dmin,mid,Dmax',np.round(v[[0,64,128]],4),'central slopes',gamma(v).round(4))
    print('Cs2-5219 RMS D by channel',np.mean((b-k[:,4:7])**2,0)**.5)
    print('Cs41/Cs2 central slope ratio',gamma(a)/gamma(b))
if __name__=='__main__':main(sys.argv[1])
