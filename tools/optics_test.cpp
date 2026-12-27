// clang++ -O3 -std=c++17 tools/optics_test.cpp -o /tmp/grain-optics
#include "../app/src/main/cpp/grain_core.cpp"
#include <cassert>
#include <fstream>
#include <sstream>
using namespace gc;

static void lens() {
    for(float sigma:{.04f,.20f,.49f,.75f,1.f,1.5f,2.75f}){
        int w=51;
        std::vector<float> a(w*w,0),tmp;
        a[w*w/2]=1;
        opticalBlur(a.data(),w,w,sigma,tmp);
        double dc=0,x2=0;
        for(int i=0;i<w*w;i++){
            int x=i%w-w/2;
            dc+=a[i];x2+=a[i]*x*x;
            assert(a[i]>=0);
        }
        assert(std::abs(dc-1)<2e-6 && std::abs(sqrt(x2)-sigma)<1e-5);
    }
    puts("Nonnegative scanner/paper PSF, unit DC and preserved variance PASS");
}
static void light(){
    Halation h;
    double r=(h.n-1)/(h.n+1);
    assert(std::fabs(fresnelInternal(0,h.n)-r*r)<1e-6);
    for(int i=0;i<=900;i++){
        float a=i*M_PI/1800;
        float f=fresnelInternal(a,h.n),b=backReflectance(a,h);
        assert(f>=0 && f<=1 && b>=f && b<=1.000001f);
        if(a>asin(1/h.n))assert(f==1);
    }
    h.nearFraction=.52f;h.nearMm=.047f;h.lobe=3.5f;
    const float all[]={1,1,1};
    for(float shortNear:{-1.f,.915f})for(int w:{5,129,1731}){
        h.shortNear=shortNear;
        const int height=73;float ppm=w/36.f;
        size_t n=w*height;
        std::vector<float> v(n*3);
        const float k[]={.005f,.4f,4.f};
        for(size_t i=0;i<v.size();i++)v[i]=k[i%3];
        returnLight(v,w,height,3,ppm,h,all);
        for(size_t i=0;i<v.size();i++)assert(std::abs(v[i]-k[i%3])<2e-5);
        for(int c=0;c<3;c++){
            std::fill(v.begin(),v.end(),0);
            v[3*(n/2)+c]=1;
            returnLight(v,w,height,3,ppm,h,all);
            assert(v[3*(n/2)+c]>0);
            for(size_t i=0;i<v.size();i++){
                assert(std::isfinite(v[i]) && v[i]>=0);
                if(i%3!=c)assert(v[i]<1e-6f);
            }
        }
    }
    puts("Fresnel, total internal reflection, edge DC, packed RGB isolation, odd sizes PASS");
}
static void preview(){
    // A Bayer image with separate green gains and row padding. Centre half
    // is a two-colour step; alter only pixels outside the optical crop.
    for(int cfa=0;cfa<4;cfa++){
        RawInfo r;r.w=160;r.h=96;r.cfa=cfa;r.white=12000;
        float gain[16];
        for(int c=0;c<4;c++){
            r.wb[c]=1+.18f*c;
            r.black[c]=100+10*c;
            for(int j=0;j<4;j++)gain[j*4+c]=1+.15f*(j%2)+.08f*(j/2)+.03f*c;
        }
        r.shading=gain;r.shW=r.shH=2;
        int stride=r.w+7,ow=20,oh=12;
        std::vector<uint16_t> raw(r.h*stride,65535);
        for(int y=0;y<r.h;y++)for(int x=0;x<r.w;x++){
            int p=(y%2)*2+x%2,c=chanAt(cfa,p);
            float green=x<80?.17f:.24f;
            float value=(c==0?(x<80?.34f:.08f):c==3?(x<80?.08f:.34f):green);
            raw[y*stride+x]=std::lround(r.black[p]+(r.white-r.black[p])*value/(r.wb[c]*shadingGain(r,c,x,y)));
        }
        std::vector<uint8_t> a(ow*oh*3),b(a.size()),d(a.size());
        float scale=previewRGB(raw.data(),stride,r,ow,oh,a.data(),2);
        for(int y=0;y<r.h;y++)for(int x=0;x<r.w;x++)
            if(x<40||x>=120||y<24||y>=72)raw[y*stride+x]=8000;
        float scale2=previewRGB(raw.data(),stride,r,ow,oh,b.data(),2);
        previewRGB(raw.data(),stride,r,ow,oh,d.data(),1);
        assert(a==b && scale==scale2 && a!=d);
        for(int i=0;i<ow*oh;i++){
            bool left=i%ow<ow/2;
            float k[]={left?.34f:.08f,left?.17f:.24f,left?.08f:.34f};
            for(int c=0;c<3;c++)assert(std::abs(a[3*i+c]-255*srgbOetf(scale*k[c]))<1.5f);
        }
    }
    puts("All 4 Bayer layouts, green order, lens shading, padded stride and 2x NIR crop PASS");
}
static void tiny(){
    for(int k=0;k<4;k++)for(int w:{1,3,7,17}){
        int h=w+1;
        Look l;l.stock=k;l.rotation=90;l.ev100=10;
        std::vector<float> img(w*h*3,.18f);
        std::vector<uint8_t> out(w*h*4);
        int ow,oh;
        developRGB(img,w,h,l,out.data(),&ow,&oh);
        assert(ow==h && oh==w);
        for(float f:img)assert(std::isfinite(f));
    }
    puts("Very small film gates and metering PASS");
}
static void headroom() {
    for(int cfa=0;cfa<4;cfa++) for(float ceiling:{1.f,16.f,256.f}) {
        RawInfo in;in.w=56;in.h=42;in.cfa=cfa;in.hdrMax=ceiling;
        in.wb[0]=2.2f;in.wb[3]=1.6f;
        std::vector<float> samples(in.w*in.h),scene(samples.size()*3);
        float m[9];ccm2020(in,m);
        auto check=[&](float r,float g,float b,float er,float eg,float eb) {
            float camera[]={r,g,b};
            for(int y=0;y<in.h;y++)for(int x=0;x<in.w;x++){
                int p=2*(y&1)+(x&1);
                float v=camera[colorAt(cfa,p)]/in.wb[chanAt(cfa,p)];
                samples[y*in.w+x]=ceiling*std::min(1.f,v);
            }
            sceneLinear(samples.data(),in,scene.data());
            for(size_t i=0;i<scene.size();i++) {
                float* row=m+3*(i%3);
                assert(std::abs(scene[i]/ceiling-(row[0]*er+row[1]*eg+row[2]*eb))<2e-5f);
            }
        };
        // Unclipped red/blue above min camera ceiling. Partial and full white
        // clipping. Single-channel clipped lights stay chromatic.
        check(1.75f,.17f,.07f,1.75f,.17f,.07f);
        check(.19f,.32f,1.32f,.19f,.32f,1.32f);
        check(1.25f,1.25f,1.25f,1.25f,1.25f,1.25f);
        check(2,2,2,2,2,2);
        check(5,5,5,2.2f,2.2f,2.2f);
        check(3,.10f,.03f,2.2f,.10f,.03f);
        check(.12f,3,.06f,.12f,1,.06f);
    }
    puts("CFA radiance, partial/full neutral clipping, coloured lamps at 1x/16x/256x PASS");
}
static void whitePoint() {
    float wb[]={1.2f,1.02f,.98f,1.31f},m[9]={},profiles[36]={};
    for(int j=0;j<4;j++)for(int i=0;i<3;i++)profiles[9*j+4*i]=1;
    assert(!fixedFilmColor(false,17,21,profiles,wb,m));
    profiles[1]=profiles[19]=-.25f;
    assert(!fixedFilmColor(false,0,21,profiles,wb,m));
    assert(!fixedFilmColor(true,21,20,profiles,wb,m));
    assert(m[0]==0 && wb[0]==1.2f);
    assert(fixedFilmColor(false,21,17,profiles,wb,m));
    assert(std::abs(wb[1]-1.02f)<1e-6f && std::abs(wb[2]-.98f)<1e-6f);
    for(int i=0;i<9;i+=3) assert(std::abs(m[i]+m[i+1]+m[i+2]-1.f)<1e-5f);
    profiles[8]=profiles[26]=0;
    assert(!fixedFilmColor(false,21,17,profiles,wb,m));
    puts("Dual illuminants, HAL fallback, singular profile and split green PASS");
}
static void sceneTests(){
    RawInfo r;
    const float neutral[]={1,1,1},invalid[]={1,0,1};
    Look l;
    sceneWhite(l,r,nullptr);
    sceneWhite(l,r,invalid);
    assert(l.whiteU==0 && l.whiteV==0);
    sceneWhite(l,r,neutral);
    auto check=[&](double X,double Z){
        double den=X+15+3*Z;
        assert(std::abs(l.whiteU-4*X/den)<1.e-5 && std::abs(l.whiteV-9/den)<1.e-5);
    };
    check(.95042966940,1.08880054703);
    l.stock=1;
    sceneWhite(l,r,neutral);
    check(1.06116513773,.44534741434);
    for(int k=0;k<4;k++){
        l.stock=k;
        for(float ev:{-3.f,6.f,8.f,10.f,15.f})for(bool flicker:{false,true})
        for(int i=-1;i<int(std::size(sources));i++){
            l.flicker=flicker;
            l.whiteU=i<0?0.f:sources[i].u;
            l.whiteV=i<0?0.f:sources[i].v;
            SceneLight test(l,ev);
            assert(test.blend>=0 && test.blend<=1 && test.irScale>0 && test.relativeRed>0);
            if(!flicker && ev>=10)assert(!test.response && test.irScale==1);
            float v[]={.8f,.5f,.05f},z[]={8,5,.5f};
            if(k==2){
                assert(test.red(v)>0 && std::abs(test.red(z)-10*test.red(v))<1.e-4f);
            } else {
                test.expose(v);test.expose(z);
                for(int c=0;c<3;c++)assert(v[c]>0 && std::abs(z[c]-10*v[c])<1.e-4f);
            }
        }
    }
    puts("D65 and tungsten neutral, missing metadata, 19 illuminants, positive linear exposures PASS");
}
static void shadowBands(){
    for(int w:{5,301,1649}){
        int h=w==5?11:145;
        std::vector<float> input(w*h*3),tmp;
        for(size_t i=0;i<input.size();i++)input[i]=.00001f*((i*3119+701)%5701);
        for(float chroma:{1.4f,4.f}){
            auto a=input,b=input;
            auto process=[&](const char* rows,std::vector<float>& out){
                setenv("SHADOW_ROWS",rows,1);
                cleanShadows(out,w,h,w/36.f,chroma,.2f,16.f,12.f,tmp);
            };
            process("4000",a);
            process("23",b);
            unsetenv("SHADOW_ROWS");
            for(size_t i=0;i<a.size();i++)assert(std::abs(a[i]-b[i])<.000003f);
        }
    }
    puts("Band boundaries, variable support, tiny gate and partial vector block PASS");
}
static void grainSampling(){
    for(float sigma:{0.f,.01f,.08f,.20f,.34f,.49f,.71f,1.4f,2.2f,3.8f}){
        auto k=cloudKernel(sigma);
        for(int lag=0;lag<=5;lag++){
            double acf=0;
            for(int i=lag;i<int(k.size());i++)acf+=k[i]*k[i-lag];
            double target=cloudCovariance(sigma,lag)/cloudCovariance(sigma,0);
            assert(std::isfinite(acf)&&std::abs(acf-target)<1.4e-6);
        }
    }
    // Edge variance and independent colour streams, including the corners.
    int w=1159,h=773;
    std::vector<float> a(w*h),b(w*h),tmp;
    for(float sigma:{.3f,1.1f,2.f}){
        clouds(a,w,h,9000,sigma,tmp);
        clouds(b,w,h,9004,sigma,tmp);
        double e=0,outer=0,xy=0;int n=0;
        for(int y=0;y<h;y++)for(int x=0;x<w;x++){
            int i=y*w+x;
            e+=a[i]*a[i];xy+=a[i]*b[i];
            if(std::min({x,y,w-1-x,h-1-y})<12){outer+=a[i]*a[i];n++;}
        }
        assert(std::abs(e/a.size()-1)<.03 && std::abs(outer/n-1)<.09 && std::abs(xy/a.size())<.028);
    }
    puts("Integrated pixel covariance, subpixel grains, edge energy and layer independence PASS");
}
static void layers(){
    for(float k:{-8.f,-4.f,0.f,4.f,8.f}){
        float p[]={k,k,k};
        tungstenInteraction(p);
        goldInteraction(p);
        for(float q:p)assert(q==k);
    }
    assert(std::abs(silverPrint(0)-.18f)<.00002f);
    float prev=0;
    for(int i=0;i<=500;i++){
        float v=silverPrint((i-250)*.01f);
        assert(v>=prev-1.e-6f && v>=.008f && v<=.887f);
        prev=v;
    }
    puts("Cs41, GOLD neutral invariance and monotone MGRC reflection, 18 percent midtone PASS");
}
int main(){
    grainSampling();layers();
    sceneTests();shadowBands();
    whitePoint();headroom();
    lens();light();preview();tiny();
}
