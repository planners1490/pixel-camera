import sys,statistics as st
med=lambda a: st.median(a) if a else float('nan')
def tone(path, night=True):
    rows=[l.split() for l in open(path)]
    R=[]
    for r in rows:
        v=list(map(float,r[1:]))
        if night and not (v[3]<0.30 and v[2]<0.14): continue
        R.append(v)
    print(f"{path}: {len(R)}/{len(rows)} images")
    print(" Y' pct 1,5,25,50,75,95,99:", ' '.join(f"{med([v[i] for v in R]):.3f}" for i in range(7)))
    print(" black RGB:", ' '.join(f"{med([v[7+i] for v in R]):.3f}" for i in range(3)), " white RGB:", ' '.join(f"{med([v[10+i] for v in R]):.3f}" for i in range(3)))
    E=[0,.04,.08,.15,.25,.4,.6,.8,1]
    for k in range(8):
        B=[v[13+5*k:18+5*k] for v in R if v[13+5*k]>0.01]
        if len(B)<5: continue
        print(f"  band {E[k]:.2f}-{E[k+1]:.2f} n={len(B):4d} frac {med([b[0] for b in B]):.3f}  r-g {med([b[1]-b[2] for b in B]):+.3f}  b-g {med([b[3]-b[2] for b in B]):+.3f}  sat {med([b[4] for b in B]):.3f}")
def lamps(path):
    L=[]
    for l in open(path):
        p=l.split(); v=list(map(float,p[1:11])); prof=[tuple(map(float,x.split('/'))) for x in p[11:]]
        L.append((v,prof))
    red=[(v,pr) for v,pr in L if v[4]-v[5]>40 and v[4]-v[6]>40 and v[3]>170]
    print(f"{path}: {len(L)} lamps, {len(red)} with red halo")
    for lo,hi in [(0,.08),(.08,.16),(.16,.3),(.3,.9)]:
        S=[(v,pr) for v,pr in red if lo<=v[1]<hi]
        if len(S)<5: continue
        w=sorted(v[2] for v,_ in S)
        print(f"  core r {lo:.2f}-{hi:.2f}mm n={len(S):4d}  width mm q25/50/75 {w[len(w)//4]:.2f}/{med(w):.2f}/{w[3*len(w)//4]:.2f}  mid RGB {med([v[4] for v,_ in S]):.0f} {med([v[5] for v,_ in S]):.0f} {med([v[6] for v,_ in S]):.0f}  bg {med([v[7] for v,_ in S]):.0f} {med([v[8] for v,_ in S]):.0f} {med([v[9] for v,_ in S]):.0f}")
        mm=[0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.3]
        print("    profile R/G/B at mm from core edge: "+'  '.join(f"{m}:{med([pr[i][0] for _,pr in S]):.0f}/{med([pr[i][1] for _,pr in S]):.0f}/{med([pr[i][2] for _,pr in S]):.0f}" for i,m in enumerate(mm)))
if sys.argv[1]=='tone': tone(sys.argv[2], len(sys.argv)<4)
else: lamps(sys.argv[2])
