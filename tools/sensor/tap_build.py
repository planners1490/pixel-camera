"""Instrument isolated host copies for end-to-end, pre-meter HIE and direct layer tests."""
from pathlib import Path
import sys,subprocess
sys.path.append('checkpoints/film-24/reproduce')
import hsibuild as h
from shutil import copytree
p=Path('.lab/work/next')
src=Path('Grain-2.5/app/src/main/cpp')
def build(key,ir=False):
    tmp=p/key
    copytree(src,tmp,dirs_exist_ok=True)
    if ir:
        mark='    gain = meterGain(rgb, w, h, look, st) * tun("IR_EXP", IR_EXP);'
        h.change(tmp,'film_physical.inc',mark,'    return;\n'+mark)
    for name,factor in [('negative.inc','filter[c]'),('film_physical.inc','gain*filter[c]')]:
        m='            light.expose(p);'
        h.change(tmp,name,m,m+'\n            if(tap25)for(int c=0;c<3;c++)tap25[p-rgb.data()+c]=p[c]/('+factor+');')
    probe=(Path('tools/calibration')/'probe.cpp').read_text()
    hook='    developRGB(rgb,w,h,l,out.data(),&ow,&oh);'
    assert probe.count(hook)==1
    inject="""
    if (camera25) {
        RawInfo inf;
        std::copy_n(camera25,4,inf.wb);
        std::copy_n(camera25+4,9,inf.ccm);
        sceneWhite(l,inf,camera25+13);
        if (!configureSensor(l,inf,camera25+13))std::abort();
    }
"""
    probe='static float* tap25=nullptr;\nextern "C" void tap(float* ptr){tap25=ptr;}\nstatic const float* camera25=nullptr;\nextern "C" void mobile_mode(const float* data){ camera25=data; }\n'+probe.replace(hook,inject+hook)
    code=tmp/'probe25.cpp'
    code.write_text(probe)
    subprocess.run(['clang++','-dynamiclib','-std=c++17','-O3','-I'+str(tmp),str(code),'-o','.lab/bin/'+key+'.dylib'],check=True)
if __name__=='__main__':
    for key in ['tap25','tap25ir']:build(key,key.endswith('ir'))

