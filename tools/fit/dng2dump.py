# DNG written by Grain (DngCreator, uncompressed 16-bit) -> tools/replay dump dir (n=1)
import struct,sys,os
src,dst=sys.argv[1],sys.argv[2]; os.makedirs(dst,exist_ok=True)
d=open(src,'rb').read(); assert d[:2]==b'II'
off=struct.unpack('<I',d[4:8])[0]; n=struct.unpack('<H',d[off:off+2])[0]; T={}
SZ={1:1,2:1,3:2,4:4,5:8,7:1,10:8,12:8}
for i in range(n):
    t,ty,c,v=struct.unpack('<HHII',d[off+2+12*i:off+14+12*i]); sz=SZ[ty]*c; p=off+10+12*i if sz<=4 else v
    raw=d[p:p+sz]
    if ty==3: T[t]=struct.unpack('<%dH'%c,raw)
    elif ty==4: T[t]=struct.unpack('<%dI'%c,raw)
    elif ty in(5,10): xs=struct.unpack('<%d'%(2*c)+('I' if ty==5 else 'i'),raw); T[t]=[xs[2*k]/xs[2*k+1] for k in range(c)]
    elif ty==12: T[t]=struct.unpack('<%dd'%c,raw)
    else: T[t]=raw
w,h=T[256][0],T[257][0]; so=T[273]; assert all(so[k+1]-so[k]==w*2 for k in range(len(so)-1))
open(dst+'/f0.raw16','wb').write(d[so[0]:so[0]+w*h*2])
pat=list(T[33422]); cfa={(0,1,1,2):0,(1,0,2,1):1,(1,2,0,1):2,(2,1,1,0):3}[tuple(pat)]
neu=T[50728]
if os.environ.get('CCT'):  # fixed white balance at a colour temperature (film balance), from ColorMatrix1/2
    K=float(os.environ['CCT'])
    def planck_xy(T):
        if T<=4000: x=-0.2661239e9/T**3-0.2343589e6/T**2+0.8776956e3/T+0.179910
        else: x=-3.0258469e9/T**3+2.1070379e6/T**2+0.2226347e3/T+0.240390
        if T<=2222: y=-1.1063814*x**3-1.34811020*x**2+2.18555832*x-0.20219683
        elif T<=4000: y=-0.9549476*x**3-1.37418593*x**2+2.09137015*x-0.16748867
        else: y=3.0817580*x**3-5.87338670*x**2+3.75112997*x-0.37001483
        return x,y
    x,y=planck_xy(K); XYZ=[x/y,1,(1-x-y)/y]
    wA=min(max((1/K-1/6504)/(1/2856-1/6504),0),1)
    CM=[T[50721][k]*wA+T[50722][k]*(1-wA) for k in range(9)]
    neu=[sum(CM[3*r+c]*XYZ[c] for c in range(3)) for r in range(3)]; neu=[v/neu[1] for v in neu]
    print('neutral@',K,neu,'asShot',T[50728])
wb=[1/neu[0],1,1,1/neu[2]]
np_=T[51041]
# CCM: ForwardMatrix (WB'd camera -> XYZ D50), mixed A/D65 by neutral, then XYZ D50 -> linear sRGB
fa,fd=T[50964],T[50965]; mix=float(os.environ.get('MIX','0.5'))
F=[fa[k]*(1-mix)+fd[k]*mix for k in range(9)]
M=[3.1338561,-1.6168667,-0.4906146,-0.9787684,1.9161415,0.0334540,0.0719453,-0.2289914,1.4052427]
ccm=[sum(M[3*r+k]*F[3*k+c] for k in range(3)) for r in range(3) for c in range(3)]
# GainMap opcodes (OpcodeList2, big-endian) -> shading [R,Ge,Go,B] per map point
ol=T[51009]; cnt=struct.unpack('>I',ol[:4])[0]; q=4; maps={}
for _ in range(cnt):
    oid,ver,fl,size=struct.unpack('>IIII',ol[q:q+16]); body=ol[q+16:q+16+size]; q+=16+size
    if oid!=9: continue
    top,left=struct.unpack('>II',body[:8]); mv,mh=struct.unpack('>II',body[32:40])
    g=struct.unpack('>%df'%(mv*mh),body[76:76+4*mv*mh]); maps[(top,left)]=(mh,mv,g)
col=lambda y,x: pat[2*y+x]  # 0 R 1 G 2 B
idx={}
for (y,x) in maps:
    c=col(y,x); idx[(y,x)]=0 if c==0 else 3 if c==2 else (1 if y==0 else 2)
mh,mv,_=next(iter(maps.values())); sh=[0.0]*(mh*mv*4)
for k,(mw,mhh,g) in maps.items():
    for i in range(mh*mv): sh[4*i+idx[k]]=g[i]
with open(dst+'/info.txt','w') as f:
    print('w',w,file=f); print('h',h,file=f); print('n 1',file=f); print('cfa',cfa,file=f); print('white',T[50717][0],file=f)
    print('black',*T[50714],file=f)
    ns=float(os.environ.get('NSCALE','1')); print('noise',*([np_[2]*ns]*4),*([np_[3]*ns]*4),file=f)
    print('wb',*wb,file=f); print('ccm',*ccm,file=f)
    print('shading',mh,mv,*sh,file=f)
print(w,h,'cfa',cfa,'wb',wb,'ccm',[round(x,3) for x in ccm],'map',mh,mv,'ISO',T.get(34855),'t',T.get(33434),'orient',T.get(274))
