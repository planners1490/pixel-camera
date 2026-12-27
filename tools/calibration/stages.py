"""Build instrumented copies that return native intermediate data before the print.
The shipping translation unit and the frozen baseline remain unchanged.
"""
from pathlib import Path
import shutil,subprocess,sys
work=Path('.lab/work')
for version in sys.argv[1:] or ['base','new']:
    cpp=Path('checkpoints/film-24/before/cpp'if version=='base'else 'app/src/main/cpp')
    for stage,marker in [('negative','    parallelFor(h,[&](int y){\n        for(int x=0;x<w;x++) film.neg('),
                         ('exposed','    std::vector<float> a(N),b(N),shared(N);')]:
        tmp=work/(version+'-'+stage)
        shutil.copytree(cpp,tmp,dirs_exist_ok=True)
        file=tmp/'negative.inc'
        s=file.read_text()
        assert s.count(marker)==1
        op=''
        if stage=='exposed' and version=='base':
            op='for(auto& v:rgb) v=std::log2(std::max(v,1e-9f)/.18f);'
        file.write_text(s.replace(marker,f'    {op}\n    return;\n'+marker))
        if stage=='negative':
            f=tmp/'film_physical.inc'
            s=f.read_text()
            mark='    const auto& device=scanner();'
            end='    std::vector<float>().swap(g);'
            assert s.count(mark)==1 and s.count(end)==1
            s=s.replace(mark,'    return;\n'+mark)
            s=s.replace(end,"""    rgb.resize(N*3);
    for(size_t i=0;i<N;i++)for(int c=0;c<3;c++)rgb[i*3+c]=E[i];
    return;
"""+end)
            f.write_text(s)
        subprocess.run(['bash','tools/calibration/build.sh',tmp.name,str(tmp)],check=True)
        if stage=='exposed' and version=='new':
            saved=file.read_text()
            statement='if(tungsten) tungstenInteraction(p); else goldInteraction(p);'
            assert saved.count(statement)==1
            try:
                file.write_text(saved.replace(statement,'if(!tungsten) goldInteraction(p);'))
                subprocess.run(['bash','tools/calibration/build.sh','cs-isolated',str(tmp)],check=True)
            finally:
                file.write_text(saved)
