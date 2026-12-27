"""Reduce per-light measures with equal light weights within camera."""
from pathlib import Path
import csv,math,statistics,json
from collections import defaultdict
p=Path('checkpoints/film-25/validation')
film=['GOLD','800T','HIE-red','K64']
def read():
    with (p/'layers.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==6804
    groups=defaultdict(list)
    for row in rows:
        light=row['family']
        for target in [light,'all']+(['artificial'] if light in ['FL','HP','LED'] else []):
            groups[row['profile'],row['stage'],row['dataset'],target,row['film'],row['device']].append(row)
    condensed={}
    for k,parts in groups.items():
        assert len(parts)==len(set(r['light']for r in parts))
        rms=lambda name:math.sqrt(statistics.mean(float(r[name])**2 for r in parts))
        condensed[k]=[rms('rms24'),rms('rms25'),statistics.mean(float(r['support']) for r in parts)]
    buckets=defaultdict(list)
    for k,q in condensed.items():buckets[k[:-1]].append(q)
    for k,q in buckets.items():
        m=[statistics.median(z) for z in zip(*q)]
        condensed[k+('median',)]=m+[sum(a[1]<a[0]for a in q),len(q)]
    with (p/'rollup.csv').open('w',newline='')as f:
        w=csv.writer(f)
        w.writerow(['profile','stage','dataset','group','film','device','rms24','rms25','support','improved','devices'])
        for k,a in sorted(condensed.items()):
            w.writerow([*k,*a,*(['',''] if len(a)==3 else [])])
    def result(pr='DNG',stage='main',ds='glossy',family='reference',device='median'):
        return [condensed[pr,stage,ds,family,k,device]for k in film]
    for prof in ['DNG','control']:
        for mode in ['main','missing','r+3','r-3','taper','bright']:
            for ds in ['glossy','forest']:
                for fam in (['reference','other','LED','FL','HP','artificial','all'] if mode=='main'else ['artificial']if mode=='bright'else ['reference','artificial']):
                    a=result(prof,mode,ds,fam)
                    print(prof,mode,ds,fam,' '.join('%s %.4f→%.4f (%d/%d)'%(k,q[0],q[1],q[3],q[4])for k,q in zip(film,a)))
    for camera in ['Huawei P10 lite','Samsung Galaxy S7 edge','Samsung Galaxy S9']:
        print(camera,['%.4f→%.4f'%(q[0],q[1])for q in result(device=camera)])
    table={prof:{mode:{ds:{group:result(prof,mode,ds,group)for group in ['reference','other','LED','FL','HP','artificial','all']if (prof,mode,ds,group,'GOLD','median')in condensed}for ds in ['glossy','forest','pine','spruce','birch']}for mode in ['main','missing','r+3','r-3','taper','bright']}for prof in ['DNG','control']}
    (p/'table.json').write_text(json.dumps(table,indent=1))
if __name__=='__main__':read()
