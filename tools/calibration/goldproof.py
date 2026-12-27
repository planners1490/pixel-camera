"""Render already measured LED densities through one common paper process.
The three columns use exactly the same inverse and projection, including
version 2.3. For presentation only. The numerical scores never use the paper.
"""
from measure import scanner,Led,work,Model
from pictures import p3to709,encode,resize
from pathlib import Path
from PIL import Image
import numpy as np,cv2 as cv,sys,json
dest=Path('checkpoints/film-24/samples')
dest.mkdir(exist_ok=True,parents=True)
def print_on_paper(D):
    led=Led(Path('app/src/main/cpp'))
    # Local inverse in the optical-density basis. This is conditioned on
    # assumed LED spectra. It is not an independent measurement of C,M,Y.
    inv=np.linalg.inv(led.basis.T).astype('f')
    a=(D@inv).clip(-.15,2.85)
    for _ in range(4):
        a=np.clip(a+(D-scanner(led,a))@inv,-.15,2.85)
    closure=abs(scanner(led,a)-D)
    print('presentation closure D median/p99/max',np.percentile(closure,[50,99,100]))
    p=Model('new').gold_print(a)
    return encode(p@p3to709.T)
def proof(n):
    q=np.load(work/f'paired{n}.npz')
    scores=[dict(np.load(work/f'scores-{n}-{ver}.npz')) for ver in ('base','new')]
    W,H=1152,768
    x0,y0=234,156
    crop=np.s_[y0:y0+H,x0:x0+W]
    board=[]
    for name,d in zip(['scan','base','new'],[q['D'],scores[0]['D'],scores[1]['D']]):
        print('frame',n,name)
        image=print_on_paper(d[crop].copy())
        board.append(resize(image,374))
        Image.fromarray(image).save(dest/f'gold-{n}-{name}.jpg',quality=97,subsampling=0)
    # An uncropped locator. The displayed crop is shown in white.
    a=scores[0]
    delta=np.mean(abs(a['pred']-a['truth']),1)-np.mean(abs(scores[1]['pred']-a['truth']),1)
    x,y=a['xy'].T.astype(int)
    f=encode(np.maximum(0,q['rgb'])@np.array([.2627,.6780,.0593],'f')*1.5)
    v=cv.cvtColor(np.uint8(f*.55),cv.COLOR_GRAY2RGB)
    for i,j,d in zip(x,y,delta):
        col=np.float32([95,237,193] if d>0 else [248,139,86])
        cv.rectangle(v,(i-7,j-7),(i+7,j+7),(col*min(.95,.45+abs(d)*12)).tolist(),-1)
    cv.rectangle(v,(x0,y0),(x0+W,y0+H),(242,242,242),2)
    Image.fromarray(v).save(dest/f'gold-{n}-mask.png',optimize=True)
    # Save all patch measurements and positions, including the borders
    # outside the crop shown in the plate.
    data=np.c_[x,y,a['truth'],a['pred'],scores[1]['pred'],delta]
    np.savetxt(work/f'gold-patches-{n}.csv',data,delimiter=',',fmt='%.7g',
        header='x,y,measured_R,G,B,prior_R,G,B,current_R,G,B,absolute_error_decrease')
    cv.imwrite(str(work/f'proof{n}.png'),np.hstack(board)[:,:,::-1])
if __name__=='__main__':
    for n in sys.argv[1:]:proof(n)
