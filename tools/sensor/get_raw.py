from pathlib import Path
import sys,hashlib,subprocess as sp, json,urllib.parse
sys.path.insert(0,'checkpoints/film-24/sensor-study')
from metadata import rows,ref,sha,url
source=Path('.lab/data/observer')
if __name__=='__main__':
    names={'1297':'s7edge','2525':'p10lite','3563':'s9'}
    got={}
    for k,name in names.items():
        row=next(r for r in rows if 'getfile.php/'+k+'/' in r[7])
        assert 'publicdomain/zero/1.0/' in row[5]
        p=source/(name+'.dng')
        if not p.exists():
            t=p.with_suffix('.part')
            ok=sp.run(['curl','-fsSL','--max-time','90','--retry','1','--connect-timeout','12','--max-filesize','32000000',url(row),'-o',str(t)])
            if ok.returncode:
                print(name,'unavailable',flush=True)
                continue
            assert hashlib.sha256(t.read_bytes()).hexdigest()==sha(row)
            t.rename(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha(row)
        got[name]=dict(device=row[1],source=url(row),license='CC0-1.0',sha256=sha(row))
        print(name,p.stat().st_size,sha(row),flush=True)
    Path('checkpoints/film-25/raw.json').write_text(json.dumps(got,indent=2))

