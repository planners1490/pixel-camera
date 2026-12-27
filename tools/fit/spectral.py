# Film layer exposures from KODAK 5219 spectral sensitivities (read off H-1-5219t) vs a colorimetric camera with
# tungsten white balance: least-squares 3x3 from linear Rec.2020 (3200K-neutral) to layer exposures.
import math, random
random.seed(7)
W=list(range(380,731,5))
def g(l,mu,s1,s2): s=s1 if l<mu else s2; return math.exp(-0.5*((l-mu)/s)**2)
def cmf(l): return (1.056*g(l,599.8,37.9,31.0)+0.362*g(l,442.0,16.0,26.7)-0.065*g(l,501.1,20.4,26.2),
                    0.821*g(l,568.8,46.9,40.5)+0.286*g(l,530.9,16.3,31.1),
                    1.217*g(l,437.0,11.8,36.0)+0.681*g(l,459.0,26.0,13.8))
X2R=[[1.7166512,-0.3556708,-0.2533663],[-0.6666844,1.6164812,0.0157685],[0.0176399,-0.0427706,0.9421031]]
def interp(pts,l):
    if l<=pts[0][0]: return pts[0][1]-(pts[0][0]-l)*0.08
    if l>=pts[-1][0]: return pts[-1][1]-(l-pts[-1][0])*0.12
    for (a,va),(b,vb) in zip(pts,pts[1:]):
        if a<=l<=b: return va+(vb-va)*(l-a)/(b-a)
logS=[  # red (cyan-forming), green (magenta-forming), blue (yellow-forming) layers: (nm, log sensitivity)
 [(560,0.2),(580,1.3),(590,2.0),(600,2.1),(620,2.4),(640,2.35),(650,2.45),(660,2.45),(670,2.2),(680,2.0),(690,1.7),(700,0.9)],
 [(450,1.0),(470,1.3),(490,1.9),(500,2.3),(520,2.5),(540,2.7),(550,2.8),(570,2.6),(580,2.4),(590,2.0),(600,0.7),(610,0.1)],
 [(380,2.5),(400,3.2),(420,3.2),(450,3.05),(470,3.05),(490,2.6),(500,2.3),(510,1.6),(520,0.9),(540,0.6),(560,0.2)]]
S=[[10**interp(c,l) for l in W] for c in logS]
def bb(T): return [1/(l*1e-9)**5/(math.exp(1.4388e-2/(l*1e-9*T))-1) for l in W]
def norm(sp): m=sum(v*cmf(l)[1] for v,l in zip(sp,W)); return [v/m for v in sp]
def gs(mu,s,a=1): return [a*math.exp(-0.5*((l-mu)/s)**2) for l in W]
def add(*sps): return [sum(v) for v in zip(*sps)]
ill={'3200K':bb(3200),'6500K':bb(6500),'LED4000':add(gs(450,10,0.6),gs(590,55,1.0)),'LED5700':add(gs(450,10,1.0),gs(560,55,0.75)),
     'HPS':add(gs(583,6),gs(597,6),gs(569,4,0.6),gs(616,5,0.5),gs(498,5,0.15),gs(467,5,0.1),[0.03]*len(W)),
     'fluor':add(gs(435,6,0.5),gs(545,6,1.0),gs(610,7,0.8),gs(490,25,0.15),gs(580,40,0.2))}
ill={k:norm(v) for k,v in ill.items()}
t=ill['3200K']
xyz=lambda sp:[sum(v*cmf(l)[i] for v,l in zip(sp,W)) for i in range(3)]
rgbraw=lambda sp:[sum(X2R[r][i]*xyz(sp)[i] for i in range(3)) for r in range(3)]
wb=[1/v for v in rgbraw(t)]
cam=lambda sp:[rgbraw(sp)[c]*wb[c] for c in range(3)]
fk=[1/sum(a*b for a,b in zip(S[c],t)) for c in range(3)]
film=lambda sp:[fk[c]*sum(a*b for a,b in zip(S[c],sp)) for c in range(3)]
train=[]
def refl():
    r=[random.uniform(0.03,0.5)]*len(W)
    for _ in range(random.randint(1,3)):
        mu=random.uniform(400,700); s=random.uniform(25,90); a=random.uniform(-0.3,0.6)
        r=[max(0.01,min(0.95,v+a*math.exp(-0.5*((l-mu)/s)**2))) for v,l in zip(r,W)]
    return r
for k,sp in ill.items():
    n=240 if k=='3200K' else 80
    train.append(sp)
    for _ in range(n): train.append([a*b for a,b in zip(refl(),sp)])
for mu in range(440,671,10): train.append(norm(gs(mu,14)))   # neon / coloured LEDs
A=[[0]*3 for _ in range(3)]; B=[[0]*3 for _ in range(3)]
for sp in train:
    c=cam(sp); f=film(sp); wgt=1/max(sum(c)/3,1e-6)**2
    for i in range(3):
        for j in range(3): A[i][j]+=wgt*c[i]*c[j]
        for r in range(3): B[r][i]+=wgt*f[r]*c[i]
def solve(A,b):
    det=lambda m: m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
    d=det(A); out=[]
    for k in range(3):
        m=[row[:] for row in A]
        for i in range(3): m[i][k]=b[i]
        out.append(det(m)/d)
    return out
M=[solve(A,B[r]) for r in range(3)]
M=[[v/sum(row) for v in row] for row in M]   # neutral stays neutral
print('M (Rec.2020 tungsten-neutral -> layer exposures R,G,B):')
for row in M: print('  ',' '.join(f'{v:+.4f}' for v in row))
err=0
for sp in train:
    c=cam(sp); f=film(sp); p=[sum(M[r][i]*c[i] for i in range(3)) for r in range(3)]
    err+=sum((a-b)**2 for a,b in zip(p,f))/max(sum(f)/3,1e-6)**2
print('rms rel err %.3f'%math.sqrt(err/len(train)/3))
for k,sp in ill.items():
    c=cam(sp); f=film(sp); print(f'{k:8s} camera {c[0]:.2f} {c[1]:.2f} {c[2]:.2f}   film {f[0]:.2f} {f[1]:.2f} {f[2]:.2f}')
