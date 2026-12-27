"""Generate CC0 Android RAW test inputs."""
import sys
sys.path.insert(0,'checkpoints/film-24/reproduce')
from science_env import *
from raw_capture import shading,ratio
import rawpy,tifffile,cv2 as cv, shutil,struct
src=Path(__file__).parent
lab=work/'next/replay'
project=lab/'app'
assets=project/'src/main/assets'
def make(name,factor,dest):
    path=Path('.lab/resume-inputs' if name.startswith('pxl') else '.lab/data/observer')/name
    with tifffile.TiffFile(path) as f, rawpy.imread(str(path)) as r:
        p=f.pages[0];tags=p.tags
        ex=tags[34665].value if 34665 in tags else {
            'ExposureTime':tags[33434].value,'FNumber':tags[33437].value,'ISOSpeedRatings':tags[34855].value}
        dt=ratio(ex['ExposureTime'])[0];fn=ratio(ex['FNumber'])[0]
        ev=np.log2(fn*fn/dt*100/ex['ISOSpeedRatings']) if fn>0 else 4.
        rotation={1:0,3:180,6:90,8:270}[tags[274].value]
        d=p if 33422 in tags else next(i for i in p.pages if 33422 in i.tags)
        pat=r.raw_pattern.flatten()
        cfa=[(0,1,1,2),(1,0,2,1),(1,2,0,1),(2,1,1,0)].index(tuple(np.where(pat==3,1,pat)))
        black=np.array(r.black_level_per_channel)[pat]
        gains=shading(d,pat)
        tagset=d.tags if 51041 in d.tags else tags
        noise=np.array(tagset[51041].value if 51041 in tagset else [.0002,1e-6]).reshape(-1,2)
        noise=noise[np.minimum(np.where(pat==3,1,pat),len(noise)-1)]
        matrix=lambda k:ratio(tags[k].value).reshape(3,3) if k in tags else np.eye(3)
        balance=np.diag(ratio(tags[50727].value))if 50727 in tags else np.eye(3)
        matrix_list=np.array([matrix(50721),balance@matrix(50723),matrix(50722),balance@matrix(50724)])
        if 50728 in tags:
            neutral=ratio(tags[50728].value)
        else:
            # Pixel 8 Pro stores AsShotWhiteXY instead of AsShotNeutral.
            # Use its daylight calibration and D65 camera matrix to form a sensor neutral.
            x,y=ratio(tags[50729].value)
            neutral=matrix_list[3]@matrix_list[2]@np.array([x/y,1.,(1-x-y)/y])
            neutral/=neutral[1]
        raw=r.raw_image_visible.copy()
        if factor!=1:
            h,w=(v//(2*factor)for v in raw.shape)
            b=np.empty((h*2,w*2),np.uint16)
            for i,j in [(0,0),(0,1),(1,0),(1,1)]:
                b[i::2,j::2]=cv.resize(raw[i::2,j::2],(w,h),interpolation=cv.INTER_AREA)
            raw=b
        h,w=raw.shape
        head=[w,h,cfa,gains.shape[1],gains.shape[0],rotation,tags[50778].value,tags[50779].value]
        meta=np.array([r.white_level,ev,*black,*noise.T.ravel(),*neutral,*matrix_list.ravel()],'<f4')
        assert len(meta)==53 and (h|w)%2==0
        with (assets/(dest+'.graw')).open('wb')as g:
            g.write(struct.pack('<8i',*head));g.write(meta.tobytes())
            g.write(gains.astype('<f4').tobytes());g.write(raw.astype('<u2').tobytes())
        print(dest,head,meta[0:2],neutral,'bytes',(assets/(dest+'.graw')).stat().st_size)
def setup():
    assets.mkdir(parents=True,exist_ok=True)
    j=project/'src/main/java/app/grain/lab';j.mkdir(parents=True,exist_ok=True)
    for file in ['build.gradle.kts','settings.gradle.kts','local.properties','gradle.properties']:
        shutil.copyfile(file,lab/file)
    (project/'build.gradle.kts').write_text('''plugins { id("com.android.application") }
android {
    namespace = "app.grain.lab"
    compileSdk = 35
    defaultConfig {
        applicationId = "app.grain.lab"
        minSdk = 30
        targetSdk = 35
        versionCode = 1
        versionName = "1"
    }
    androidResources { noCompress += "graw" }
}
''')
    (project/'src/main/AndroidManifest.xml').write_text('''<manifest xmlns:android="http://schemas.android.com/apk/res/android">
<application android:label="Grain local replay" android:allowBackup="false" />
<instrumentation android:name="app.grain.lab.Replay" android:targetPackage="app.grain.camera" android:label="Grain RAW test"/>
</manifest>
''')
    shutil.copyfile(src/'Replay.java',j/'Replay.java')
    make('pxl8pro.dng',6,'small')
    make('pxl7pro.dng',1,'native')
    if '--prints' in sys.argv:
        for n in ['pxl8pro','pxl7pro','p10lite','s7edge','s9']:make(n+'.dng',1,n)
if __name__=='__main__':setup()
