"""Bounded interlayer responses with a matched neutral axis. All splits
are by whole illuminant/booth setup, never by random individual swatches.
Development data only. No changes to the lab-scan files or the film strip.
"""
from paired800 import *
from scipy.optimize import least_squares
groups=[[0],[1,2],[5,6,7,8],[9,10,11,12]]
def dataset():
    model=Model('cs-isolated')
    table={}
    for k in DEVELOPMENT:
        initial=work/'before-coupling'
        src=initial if (initial/f'chart{k}.json').exists() else cache
        a=dict(np.load(src/f'chart{k}.npz'))
        s=model.render(1,a['scene'],sd=0,grain=0,ev100=float(a['ev100']),uv=a['white'])
        e=sample(s,a['patchXY'],s.shape[1])
        obs=json.loads((src/f'chart{k}.json').read_text())['new']
        table[k]=e+obs['offset'],a['ref']
    return table
def channel_terms(x):
    r,g,b=x.T
    w=1/np.sqrt(1+((r-g)**2+(r-b)**2+(g-b)**2)/18)
    return np.stack([r-g,r-b,g-r,g-b,b-r,b-g],1).reshape(len(x),3,2)*w[:,None,None]
def lab(x):
    q=np.maximum(0,(x@sRGB.T)/[.950455927,1.,1.08905775])
    v=np.where(q>(6/29)**3,np.cbrt(q),q*(29/6)**2/3+4/29)
    X,Y,Z=v.T
    return np.stack([116*Y-16,500*(X-Y),200*(Y-Z)],1)
def weights(p):
    if len(p)==1:return np.full((3,2),p[0])
    if len(p)==3:return np.repeat(p[:,None],2,axis=1)
    return np.asarray(p).reshape(3,2)
model=Model('new')
def render(x,p):
    d=(channel_terms(x)*weights(p)).sum(2)
    return (model.cs41_print(x+d)@p3to709.T).clip(0,1)
def train(table,keys,n,reg=18,lo=0):
    x,y=[np.vstack(z)for z in zip(*[table[k]for k in keys])]
    target=lab(y)
    def diff(p):
        err=lab(render(x,p))-target
        # Reduce the impact of clipped and strongly scanner-dependent patches.
        return np.r_[err.ravel()/np.sqrt(len(x)),p*reg]
    def jac(p):
        dirs=np.eye(n)*.0008
        return np.stack([(diff(p+d)-diff(p-d))/.0016 for d in dirs],1)
    return least_squares(diff,np.full(n,.02),jac=jac,bounds=(lo,.23),
                         loss='soft_l1',f_scale=5./np.sqrt(len(x)),max_nfev=50).x
def test(table):
    def avg(k,p):
        x,y=table[k]
        return score(y,render(x,p))[1].mean()
    def report(p):return [np.mean([avg(k,p) for k in test]) for test in groups]
    print('baseline mean dE00 by illuminant',np.round(report([0]),3))
    for n,reg,low in [(1,12,0),(3,12,0),(6,12,0),(6,22,0),(6,12,-.15),(6,24,-.15)]:
        cv=[];terms=[]
        for j,test in enumerate(groups):
            fit=train(table,[a for a in DEVELOPMENT if a not in test],n,reg,low)
            terms.append(fit)
            cv.append(report(fit)[j])
        final=train(table,DEVELOPMENT,n,reg,low)
        print(n,reg,low,'leave-light-out',np.round(cv,3),'average',round(np.mean(cv),4))
        print('folds',np.round(terms,4))
        print('all development',final.round(4),np.round(report(final),3))
if __name__=='__main__':test(dataset())

def reduced(table):
    # Shared terms that do not change sign across fits. Test attenuation to
    # avoid applying a particular scanner's full transform to other cameras.
    for p in [[0]*6,[0,0,0,.10,.08,0],[0,0,0,.16,.13,0],[0,0,0,.20,.16,0],[0,0,0,.23,.20,0],[0,-.08,0,.2,.16,0],[0,-.15,0,.23,.23,0]]:
        by_group=[];dev=[];tails=[];direct=[]
        for row in groups:
            sub=[]
            for k in row:
                x,y=table[k]
                ev=json.loads((cache/f'chart{k}.json').read_text())['new']['offset']
                de=score(y,render(x,p))[1]
                sub.append(de.mean())
                direct.append(score(y,render(x-ev,p))[1].mean())
                tails.append(np.percentile(de,95))
            by_group.append(np.mean(sub))
            dev.extend(sub)
        print('candidate',p,'mean %.3f 95th %.3f direct %.3f'%(np.mean(dev),np.mean(tails),np.mean(direct)),np.round(by_group,3))
