"""Decode every Android output and inspect the colour and raw metadata."""
from PIL import Image,ImageCms
from pathlib import Path
import rawpy,io,numpy as np,re,hashlib
d=Path('checkpoints/film-24/device')
a=Path('.lab/work/android')
results=(d/'session.log').read_text()
assert not any(t in results for t in ['FATAL','develop failed','Abort message'])
shots=re.findall(r'develop stock=(\d).*?rot=(\d+) zoom=(\d)',results)
print('log shots',shots)
assert shots[-5:]==[('0','90','1'),('1','90','1'),('3','90','1'),('2','90','1'),('2','90','2')]
for name in ['0','1','2','3','2-zoom']:
    jpeg=d/('capture-'+name+'.jpg')
    im=Image.open(jpeg)
    im.load()
    profile=ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))
    desc=ImageCms.getProfileDescription(profile).strip()
    std=np.array(im,dtype='f').std()
    assert im.size==(1392,1856) and std>5 and 'P3' in desc
    data=d/f'capture-{name}.dng'
    if not data.exists():data=a/(name+'.dng')
    with rawpy.imread(str(data)) as raw:
        arr=raw.raw_image_visible
        med=np.percentile(arr,[1,50,99])
        assert arr.shape==(1392,1856) and med[2]>med[0]+50
        print(name,'JPEG',im.size,desc,'pixel sigma %.1f'%std,'RAW',arr.shape,'p1 p50 p99',med,'DNG SHA256',hashlib.sha256(data.read_bytes()).hexdigest())
