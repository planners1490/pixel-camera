"""Full native colour, optics and paper at two distinct source scales.
Intensity and source spectrum are unknown. Score median small lamps and
the envelope at two extended-source levels. Use width, peak and integral,
with a weak shrinkage penalty to keep the problem constrained.
"""
from lamp_bench import bench,optics
from halo_fit import measured,rows,simulate
from itertools import product
import os,sys,numpy as np
# 'arc2' is the archived pre-grain development build. Fresh workspaces
# can repeat the sensitivity study on the locked current build.
engine='arc2' if os.path.isfile('.lab/bin/arc2.dylib') else 'new'
keys=['NEAR','NEAR_G','SIGMA','LOBE','R','G','B']
def setparam(z):
    for k,x in zip(keys,z):
        os.environ['T_'+k]=str(x)
def limits():
    obs=rows(measured())
    fixture=np.loadtxt(optics/'scanner.csv',delimiter=',')
    fs=np.stack([np.median(q,0) for q in (fixture[6:],fixture[:6])])[:,[1,3,4,5,6]]
    return np.median(obs,0),fs
target,bench_target=limits()
def evaluation(lib,z,width=2160,ppm=72,white=(1,1,1),bg=.005,large=None):
    setparam(z)
    values=rows(simulate(lib,w=width,white=white,background=bg))
    obs=np.nanmedian(values,0)
    # The small reference and ladder core distributions are not identical.
    # Keep both populations. Penalize loss of visible lamps.
    size=(obs-target)/[.10,.095,.07,.075,.055]
    cost=float(np.mean(size[1:]**2)+max(0,36-len(values))**2/60)
    if large is None:large=white
    a,_=bench(lib,ppm=ppm,color=large)
    prof=a[:,[1,3,4,5,6]]
    diff=prof[:,None]-bench_target[None]
    diff/=np.array([.09,.11,.08,.10,.055])
    fit=np.nan_to_num(np.mean(diff**2,2),nan=1000)
    # Avoid selecting a model whose match depends on one particular EV.
    # For the two levels, choose two adjacent EVs in increasing order.
    joint=(fit[1:]+fit[:-1])*.5
    A=joint[:,0,None]+joint[None,:,1]
    A[np.tril_indices(len(joint))]=np.inf
    i,j=np.unravel_index(A.argmin(),A.shape)
    edge=A[i,j]*.5
    return [np.sqrt(.5*(cost+edge)),np.sqrt(cost),np.sqrt(edge),len(values),*obs,*a[[i,j],0],*np.nanmean(prof[j:j+2],0)]
def trial(z):
    a=evaluation(engine,z)
    print('trial',*['%.5f'%v for v in [*z,*a]],flush=True)
    return [*z,*a]
def search():
    print('targets',target,bench_target,flush=True)
    found=[trial([.52,.52,.047,3.5,.066,.044,.012])]
    for lobe,sigma,(nr,ng),(r,g) in product([2.2,3.5,5.5],[.035,.055],[(.14,.72),(.35,.75),(.53,.78),(.65,.85)],[(.065,.044),(.075,.052),(.09,.056),(.105,.061)]):
        found.append(trial([nr,ng,sigma,lobe,r,g,.012]))
    np.savetxt(optics/'joint.csv',sorted(found,key=lambda q:q[7]),delimiter=',',fmt='%.6g',header=','.join(keys)+',error,small,extended,n,r,peak,peakR,halfR,width,EV1,EV2,extendedR,peak,peakR,halfR,integral')
if __name__=='__main__':search()

def refine():
    found=[]
    for nr,ng in [(.57,.88),(.61,.856),(.68,.87),(.74,.90),(.79,.915)]:
        for lobe,sigma,(r,g) in product([1.25,1.85,2.5],[.048,.060],[(.066,.048),(.081,.056),(.098,.066)]):
            found.append(trial([nr,ng,sigma,lobe,r,g,.012]))
    np.savetxt(optics/'joint2.csv',sorted(found,key=lambda q:q[7]),delimiter=',',fmt='%.6g')

def robust():
    search=np.vstack([np.loadtxt(optics/f'{name}.csv',delimiter=',')for name in ['joint','joint2']])
    candidates=search[search[:,7].argsort()[:10],:7]
    rows=[]
    for z in np.vstack([[.52,.52,.047,3.5,.066,.044,.012],candidates]):
        ret=[]
        for w,ppm,c,bg in [(2400,144,(1,1,1),.005),(2080,108,(1,.95,.83),.0015),(2664,96,(.91,1,1.12),.013)]:
            vals=evaluation(engine,z,w,ppm,c,bg)
            ret.append(vals)
        ret=np.array(ret)
        std=ret[:,0].std()
        rows.append([ret[:,0].mean()+.3*std,*z,*ret[:,0],*ret.mean(0)[1:3],*ret[0,4:]])
        print('test',np.round(rows[-1][:13],4),flush=True)
    np.savetxt(optics/'robust.csv',sorted(rows),delimiter=',',fmt='%.7g')
