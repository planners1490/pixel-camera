import sys,statistics as st
night=set()
if len(sys.argv)>2:
    for l in open(sys.argv[2]):
        p=l.split(); v=list(map(float,p[1:8]))
        if v[3]<0.30 and v[2]<0.14: night.add(p[0])
R=[]
for l in open(sys.argv[1]):
    p=l.split()
    if night and p[0] not in night: continue
    R.append((float(p[3])-float(p[4]), float(p[3]), float(p[4]), float(p[5]), float(p[6])))
d=sorted(r[0] for r in R); n=len(d)
print(f"{sys.argv[1]}: n={n}  red spill (near-far) q10/25/50/75/90: {d[n//10]:+.3f} {d[n//4]:+.3f} {d[n//2]:+.3f} {d[3*n//4]:+.3f} {d[9*n//10]:+.3f} | redness near {st.median(r[1] for r in R):+.3f} far {st.median(r[2] for r in R):+.3f} | Y near {st.median(r[3] for r in R):.3f} far {st.median(r[4] for r in R):.3f} | share >+0.02: {sum(1 for x in d if x>0.02)/n:.0%}")
