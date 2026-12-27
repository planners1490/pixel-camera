"""Inspect every new Camera2 export including the embedded TIFF metadata."""
from pathlib import Path
from PIL import Image,ImageCms
import rawpy, tifffile as tf, numpy as np,io,hashlib,json,shutil
q=Path('checkpoints/film-25')
p=Path('.lab/work/next')
data=[]
for ext,stocks in [('tif',[0,2]),('dng',[0,1,3,2])]:
    for k in stocks:
        f=p/f'{ext}-{k}.{ext}'
        j=q/'device'/f'{ext}-{k}.jpg'
        im=Image.open(j)
        im.load()
        profile=ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(im.info['icc_profile']))).strip()
        assert 'Display P3'in profile and np.array(im).std()>4
        record=dict(film=k,format=ext,jpeg=list(im.size),profile=profile,
                    jpegSHA=hashlib.sha256(j.read_bytes()).hexdigest(),rawSHA=hashlib.sha256(f.read_bytes()).hexdigest())
        with tf.TiffFile(f)as t:
            tags=t.pages[0].tags
            assert tags[274].value==6
            record.update(orientation=int(tags[274].value))
            if ext=='tif':
                page=t.pages[0]
                a=page.asarray()
                assert a.shape==(960,1280)and a.dtype==np.uint16 and tags[262].value==32803
                assert tags[33421].value==(2,2) and tags[33422].value==bytes([0,1,1,2])
                info=json.loads(page.description)
                assert info['camera2Cfa']==0 and info['whiteLevel']==1023 and info['blackLevels']==[64]*4
                assert info['baseFrames']==1 and info['orientation']==6 and info['schema']=='Grain.CFA.1'
                assert a.max()<=info['whiteLevel']
                assert f.read_bytes()[tags[273].value[0]:]==a.astype('<u2').tobytes()
                record.update(description=info)
            else:
                with rawpy.imread(str(f))as raw:
                    a=raw.raw_image_visible.copy()
                    assert a.shape==(1392,1856)and raw.white_level==4000
                    assert a.max()<=4000 and a.dtype==np.uint16
        assert a.std()>4 and im.size==a.shape
        record.update(rawSize=list(a.shape[::-1]),min=int(a.min()),max=int(a.max()),
                      quantiles=np.percentile(a,[1,50,99]).tolist())
        data.append(record)
        if k==0:shutil.copyfile(f,q/'device'/f'example.{ext}')
        print(k,ext,im.size,profile,a.shape,record['quantiles'])
(q/'validation'/'saved.json').write_text(json.dumps(data,indent=2))
