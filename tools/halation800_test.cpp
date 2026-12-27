// Build standalone with clang++ -std=c++17 tools/halation800_test.cpp.
// No private camera captures, external libraries or development switches needed.
#include "../app/src/main/cpp/grain_core.cpp"
#include <cassert>
#include <chrono>
#include <cstdio>
using gc::Look;
using BeamField=gc::TungstenReturn;
using V=std::vector<float>;

static void psf() {
    float prior=1.f;
    for(int i=0;i<=100;i++){
        float v=BeamField::isolatedFraction(i*.01f);
        assert(v>=0.f && v<=prior);
        if(i<26)assert(v==1.f);
        if(i>56)assert(v==0.f);
        prior=v;
    }
    constexpr float n=1.48f, d=.1475f;
    const double critical=2*d/std::sqrt(n*n-1);
    assert(gc::fresnelInternal(std::asin(1/n)+.01f,n)==1.f);
    for(int p:{16,24,32,50,64,96,128}){
        int r=int(std::ceil(.86*p)), s=2*r+1;
        auto k=BeamField::kernel(p,r);
        double sums[9]{},mx[9]{},my[9]{},dist[9]{};
        double a=0,b=0,c=0,tight=0,cx=0,cy=0,ln=0,lt=0,lx=0,ly=0,far=0,farLine=0;
        int i=0;
        for(int y=-r;y<=r;y++) for(int x=-r;x<=r;x++){
            const auto& q=k[(y+r)*s+x+r];
            assert(q.nearR>=0 && q.tir>=0 && q.nearG>=0 && q.tight>=0);
            assert(q.lineNear>=0 && q.lineTir>=0);
            const float weights[]={q.resolved,q.caustic,q.diffuse,q.second,
                                   q.basis[0],q.basis[1],q.basis[2],q.basis[3],q.basis[4]};
            for(int band=0;band<9;band++){
                const float dose=weights[band];
                assert(dose>=0 && dose<=1);
                sums[band]+=dose;mx[band]+=dose*x;my[band]+=dose*y;
                dist[band]+=std::hypot(x,y)*dose/p;
            }
            ln+=q.lineNear;lt+=q.lineTir;
            lx+=x*q.lineTir;ly+=y*q.lineTir;
            if(std::hypot(double(x),double(y))>.42*p){
                far+=q.tir;farLine+=q.lineTir;
            }
            tight+=q.tight;a+=q.nearR;b+=q.tir;c+=q.nearG;
            cx+=x*q.tir;cy+=y*q.tir;
            if(y==0 && x>=0 && q.tir>k[r*s+i+r].tir)i=x;
        }
        for(int band=0;band<9;band++){
            assert(std::abs(sums[band]-1)<2.e-5 && std::hypot(mx[band],my[band])<.0001);
        }
        assert(dist[4]<dist[5] && dist[5]<dist[7] && dist[6]<dist[7] && dist[7]<dist[8]);
        assert(dist[3]>dist[1] && dist[3]<dist[2]);
        assert(dist[2]>dist[1] && dist[2]>dist[0]);
        std::printf("Resolved, selective, extended and decorrelated return %d/mm, mean radii %.6f %.6f %.6f %.6f\n",p,dist[0],dist[1],dist[2],dist[3]);
        assert(std::abs(tight-1)<2e-5);
        assert(std::abs(ln-1)<2e-5 && std::abs(lt-1)<2e-5);
        assert(std::hypot(lx,ly)<.0001 && farLine>0 && farLine<far);
        std::printf("Narrow band %d/mm integrals %.8f %.8f tail %.7f vs %.7f\n",p,ln,lt,farLine,far);
        assert(std::abs(a-1)<2e-5 && std::abs(b-1)<2e-5 && std::abs(c-1)<2e-5);
        assert(std::hypot(cx,cy)<.0001);
        const double mode=double(i)/p;
        assert(mode>=critical-.5/p && mode<critical+.045+.5/p);
        std::printf("PSF %3d/mm integrals %.8f %.8f %.8f %.8f | critical %.5f mode %.5f mm\n",p,a,b,c,tight,critical,mode);
    }
}
struct Result {double energy=0,x=0,y=0;};
static Result sample(int w,int h,int x,int y,float lower,float white,int zoom,
                     int film=1,float amount=1,float ev=1,bool flat=false){
    V raw(w*h,flat?lower:.12f),rgb(3*w*h,.17f);
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++)
        for(int v=0;v<2;v++)for(int u=0;u<2;u++){
            int xx=x+2*i+u, yy=y+2*j+v;
            if(xx>=0&&xx<w&&yy>=0&&yy<h)raw[w*yy+xx]=lower;
        }
    Look l;l.stock=film;l.halation=amount;l.haloWhite=white;l.haloZoom=zoom;l.haloBayer=raw.data();
    BeamField field;field.build(rgb.data(),w,h,l,2,ev);
    Result t;
    if(!field.active())return t;
    for(int j=0;j<h;j++)for(int i=0;i<w;i++){
        auto q=field.at(i,j);
        assert(q.r>=0&&q.g>=0&&q.r<1e3&&q.g<1e3);
        assert(q.b>=0 && q.b<1e3 && q.oblique>=0 && q.oblique<=q.r+.0001f);
        if(x==0&&i>w*.75)assert(q.r==0&&q.g==0);
        t.energy+=q.r;t.x+=i*q.r;t.y+=j*q.r;
    }
    assert(t.energy>0);
    t.x/=t.energy;t.y/=t.energy;return t;
}
static void isolated(){
    for(int z:{1,2})for(int w:{13,24,107,512,1029}){
        for(float k:{.12f,.945f,.963f,.99f,1.f,4.f,256.f}){
            assert(sample(w,w/2+1,6,12,k,std::max(k,1.f),z,1,1,2,true).energy==0);
        }
    }
    constexpr int w=1028,h=686,x=414,y=302;
    for(int z:{1,2}){
        auto e=[&](float v,float white=1,float amount=1,float ev=0,int stock=1){
            return sample(w,h,x,y,v,white,z,stock,amount,ev).energy;
        };
        for(int k:{0,2,3})assert(e(1,1,1,1,k)==0);
        assert(e(1,1,0)==0&&e(1,1,1,10)==0&&e(.94f)==0);
        const auto a=sample(w,h,x,y,1,1,z);
        std::printf("zoom %d energy %.6f centroid %.3f %.3f\n",z,a.energy,a.x,a.y);
        assert(a.energy>0);
        assert(std::abs(a.x-(z==1?x+.5:2*(x-((w/4)&~1))+1.5))<.05);
        assert(std::abs(a.y-(z==1?y+.5:2*(y-((h/4)&~1))+1.5))<.05);
        assert(std::abs(e(1,1,2)/a.energy-2)<1e-5);
        assert(e(1,16)==0&&e(1.25f,16)>0&&e(1.25f,16)<=e(6,16));
        assert(e(6,16)<=a.energy*1.0001&&std::abs(e(16,16)-a.energy)<.0001);
        auto b=sample(h,w,y,x,1,1,z);
        assert(std::abs(a.x-b.y)+std::abs(a.y-b.x)<.01);
    }
    assert(sample(w,h,0,0,1,1,1).energy>0);
    assert(sample(w,h,0,0,1,1,2).energy==0);
    std::puts("uniform fields, clipping, HDR bounds, odd sizes, zoom, axis swap and no wrap OK");
}
static void stock(){
    const int w=456,h=308;
    V raw(w*h,.1f),src(w*h*3,.08f);
    for(int j=151;j<157;j++)for(int i=225;i<231;i++){
        raw[j*w+i]=1;
        for(int k=0;k<3;k++)src[(j*w+i)*3+k]=1.5f;
    }
    for(int k:{0,1,2,3})for(int a:{0,1}){
        auto render=[&](bool with,int angle){
            Look l;l.stock=k;l.ev100=0;l.grain=0;l.halation=a;l.rotation=angle;
            if(with)l.haloBayer=raw.data();
            auto rgb=src;std::vector<uint8_t> out(4*w*h);int x,y;
            gc::developRGB(rgb,w,h,l,out.data(),&x,&y);
            assert(x==(angle?h:w)&&y==(angle?w:h));
            for(float q:rgb)assert(q>-1e4&&q<1e4);
            return out;
        };
        auto a0=render(false,0),a1=render(true,0);
        assert((a0!=a1)==(k==1&&a==1));
        if(k==1&&a){
            auto rot=render(true,90);
            for(int y=0;y<h;y++)for(int x=0;x<w;x++)for(int c=0;c<4;c++)
                assert(rot[4*(x*h+h-1-y)+c]==a1[4*(y*w+x)+c]);
        }
    }
    std::puts("stock isolation, OFF, full-path finite output, exact RGBA rotation OK");
}
static void evidence(){
    for(const int w:{514,2048}){
    const int h=311,stride=w+9,pw=w/2;
    for(int cfa=0;cfa<4;cfa++){
        gc::RawInfo r;r.w=w;r.h=h;r.white=4095;r.cfa=cfa;
        for(int p=0;p<4;p++)r.black[p]=110+4*p;
        std::vector<uint16_t> s(h*stride),t(h*stride);
        V b(w*h,.003f),scene(w*h*3,.002f);
        const int x=202,y=142;
        for(int j=0;j<h;j++)for(int i=0;i<w;i++){
            int phase=(i&1)+2*(j&1);
            int k=j*stride+i;
            s[k]=t[k]=uint16_t(r.black[phase]);
            if(i>=x && i<x+2 && j>=y && j<y+2){
                s[k]=4095;
                t[k]=uint16_t(r.black[phase]+(4095-r.black[phase])*.3f);
                b[j*w+i]=1.f;
            }
            if(std::abs(i-x)<5 && std::abs(j-y)<5){
                int a=j*w+i;
                if(b[a]<1)b[a]=.12f;
                scene[3*a]=.45f;
                scene[3*a+1]=scene[3*a+2]=.07f;
            }
        }
        const uint16_t* v[]={s.data(),t.data()};int steps[]={stride,stride};
        std::vector<uint8_t> mask;
        for(float first:{2.f,16.f}){
            float ratios[]={first,256};
            for(int count:{0,1,2}){
                auto a=b,c=b;auto u=r,z=r;
                gc::recoverHighlights(a.data(),v,steps,ratios,count,u,&mask);
                gc::recoverHighlights(c.data(),v,steps,ratios,count,z);
                assert(a==c&&u.hdrMax==z.hdrMax);
                if(count==0){assert(mask.empty());continue;}
                assert(mask.size()==size_t(pw)*(h/2));
                assert(mask[(y/2)*pw+x/2]==(count==1?255:0));
                assert(std::count(mask.begin(),mask.end(),255)==(count==1?1:0));
                if(count==1){
                    assert(a[w*y+x]<.95f*u.hdrMax);
                    Look l;l.stock=1;l.halation=1;l.haloBayer=a.data();l.haloWhite=u.hdrMax;
                    BeamField prior,with;
                    prior.build(scene.data(),w,h,l,2,1);
                    l.haloShort=mask.data();
                    with.build(scene.data(),w,h,l,2,1);
                    assert(with.active());
                    float old=prior.active()?prior.at(x,y).r:0;
                    // When the dose bound is already met, the two paths
                    // agree. At higher sampling density this is a point
                    // with a greater prior dose than was directly seen.
                    float verified=with.at(x,y).r;
                    assert(verified>=old);
                    std::printf("CFA %d width %d short %.0f return %.6f -> %.6f\n",cfa,w,first,old,verified);
                    if(w==2048 || first==2.f)assert(verified>old);
                }
            }
        }
    }
    }
    std::puts("short clip evidence survives averaging, last short wins, no merge change, four CFAs OK");
}
// Joint saturation, spectral and sensor-coordinate invariants. Two adjacent
// full wells are unresolved. Digital zoom alone cannot quadruple their flux.
static void unresolvedEmitter(){
    constexpr int w=2048,h=384,x=1016,y=194;
    V raw(w*h,.04f),scene(3*w*h,.08f);
    for(int j=0;j<2;j++)for(int i=0;i<4;i++)raw[(y+j)*w+x+i]=1.f;
    double fluence[2]={};
    for(int z:{1,2}){
        Look l;l.stock=1;l.halation=1;l.haloZoom=z;l.haloBayer=raw.data();
        for(float red:{1.85f,4.1f}){
            for(int i=0;i<w*h;i++){
                scene[3*i]=.08f*red;
                scene[3*i+2]=.08f*(red<2?1:1.9f);
            }
            BeamField field;
            field.build(scene.data(),w,h,l,1,1);
            if(red<2){
                for(auto q:field.map)assert(q.line==0.f);
                continue;
            }
            assert(field.active());
            double energy=0,mx=0,my=0;
            for(int j=0;j<h;j++)for(int i=0;i<w;i++){
                auto q=field.at(i,j);
                assert(q.line>=0&&q.r>=0&&q.g>=0&&q.line<1);
                energy+=q.line;mx+=q.line*i;my+=q.line*j;
            }
            assert(energy>0);
            fluence[z-1]=energy;
            const double x0=z==1?x+1.5:2*(x-w/4+1.5)+.5;
            const double y0=z==1?y+.5:2*(y-h/4+.5)+.5;
            assert(std::hypot(mx/energy-x0,my/energy-y0)<.01);
            std::printf("unresolved %dx flux %.6f centroid %.3f %.3f\n",z,energy,mx/energy,my/energy);
        }
    }
    assert(std::abs(fluence[0]/fluence[1]-1)<1e-4);
    std::puts("narrowband isolation, conserved unresolved flux and subcell centroid OK");
}

// A real unresolved bright patch, not an isolated impulsive photosite,
// should survive both levels. Also verify the default API, ratio/stock
// gates, odd borders, four CFA phases, strides and caller-owned samples.
static void highlightDetail(){
    const float ratios[]={16,256}, shallow[]={2,4};
    Look look;look.stock=1;look.halation=1;
    assert(!gc::usePeakRecovery(look,nullptr,0));
    assert(!gc::usePeakRecovery(look,ratios,1));
    assert(!gc::usePeakRecovery(look,shallow,2));
    assert(gc::usePeakRecovery(look,ratios,2));
    for(int s:{0,2,3}){
        look.stock=s;
        assert(!gc::usePeakRecovery(look,ratios,2));
    }
    look.stock=1;look.halation=0;
    assert(!gc::usePeakRecovery(look,ratios,2));
    constexpr int w=181,h=123,st=192,x=74,y=64;
    for(int phase=0;phase<4;phase++)for(int supported:{0,1}){
        gc::RawInfo info;info.w=w;info.h=h;info.cfa=phase;info.white=4095;
        for(int i=0;i<4;i++)info.black[i]=143;
        std::vector<uint16_t> a(st*h,143),b(st*h,143);
        V base(w*h,.005f);
        for(int j=0;j<2;j++)for(int i=0;i<2;i++){
            if(!supported && (i||j))continue;
            const int k=(y+j)*st+x+i;
            a[k]=4095;b[k]=143+1976; // 128 in base-exposure units
            base[(y+j)*w+x+i]=1;
        }
        base.back()=1.f; // incomplete CFA cell at both borders
        a[(h-1)*st+w-1]=b[(h-1)*st+w-1]=4095;
        const auto snapshotA=a,snapshotB=b;
        const uint16_t* frames[]={a.data(),b.data()};
        const int stride[]={st,st};
        for(int count=1;count<=2;count++){
            auto original=base,detail=base;
            auto r0=info,r1=info;
            std::vector<uint8_t> c0,c1;
            gc::recoverHighlights(original.data(),frames,stride,ratios,count,r0,&c0);
            gc::recoverHighlights(detail.data(),frames,stride,ratios,count,r1,&c1,true);
            assert(r0.hdrMax==r1.hdrMax && c0==c1 && snapshotA==a && snapshotB==b);
            if(!supported || count==1)assert(original==detail);
            else{
                assert(original[y*w+x]<2.f);
                assert(std::abs(detail[y*w+x]-128.f)<.001f);
                assert(detail.back()==original.back());
                std::printf("CFA %d 1/16 + 1/256 compact %.5f -> %.5f (expected 128)\n",
                            phase,original[y*w+x],detail[y*w+x]);
            }
        }
    }
    std::puts("deep bracket, sparse hot pixel fallback, ratio gates, odd edges and stride OK");
}

// Only the maximum photosite of these partially clipped red lamps saturates.
// A neutral shoulder, uniform field, hot pixel, OFF or measured HDR must not
// acquire a censored narrow-band return. Rotate CFA phase without changing dose.
static void partialEmitter(){
    const int w=2304,h=256;
    auto run=[&](int phase,float red,bool single,float limit,float effect){
        V bay(w*h,.004f),rgb(w*h*3,.004f);
        for(int j=-6;j<=6;++j)for(int i=-6;i<=6;++i){
            float radius=std::hypot(i,j);
            bool hot=single?radius==0:radius<=2.f;
            if(radius>3.2f)continue;
            for(int k=0;k<4;k++){
                int u=w/2+2*i+k%2,v=h/2+2*j+k/2;
                int z=v*w+u;
                bay[z]=hot?(k==phase?1.f:.55f):.12f;
                rgb[3*z]=.15f*red;rgb[3*z+1]=rgb[3*z+2]=.15f;
            }
        }
        Look l;l.stock=1;l.haloBayer=bay.data();l.haloWhite=limit;l.halation=effect;
        BeamField m;m.build(rgb.data(),w,h,l,2,1);
        if(!m.active())return 0.;
        double sum=0;
        for(const auto& q:m.map){assert(q.r>=0 && q.g>=0 && q.r<100 && q.g<100);sum+=q.r;}
        return sum;
    };
    double first=run(0,2.5f,false,1,1);
    assert(first>0);
    for(int j=0;j<4;j++){
        assert(std::abs(run(j,2.5f,false,1,1)/first-1)<1e-5);
        assert(run(j,1,false,1,1)==0 && run(j,2.5f,true,1,1)==0);
        assert(run(j,2.5f,false,16,1)==0 && run(j,2.5f,false,1,0)==0);
    }
    std::puts("Partial red clipping, phase, neutral, hot site, HDR and OFF controls OK");
}
// Unsaturated surround with a well-defined red shoulder.
// Subcritical-size partial clipping must not generate a strong outer ring.
static void distantSignal(){
    constexpr int w=4608,h=256;
    auto run=[](float rad){
        V m(w*h,.001f),a(3*w*h,.001f);
        for(int j=-10;j<=10;j++)for(int i=-10;i<=10;i++){
            float r=std::hypot(i,j);
            if(r>rad+1.1f)continue;
            for(int t=0;t<4;t++){
                int k=w*(h/2+j*2+t/2)+w/2+i*2+t%2;
                m[k]=(r<=rad?(t==1?1.f:.53f):.12f);
                a[3*k]=.42f;a[3*k+1]=.135f;a[3*k+2]=.075f;
            }
        }
        Look l;l.stock=1;l.halation=1;l.haloWhite=1;l.haloBayer=m.data();
        BeamField f;f.build(a.data(),w,h,l,1,2);assert(f.active());
        double inner=0,outer=0,dose=0;
        for(int j=-60;j<=60;j++)for(int i=-60;i<=60;i++){
            double r=std::hypot(i,j)/128;
            auto q=f.at(w/2+i,h/2+j);dose+=q.r;
            if(r<.125)inner=std::max(inner,double(q.r));
            if(r>.22&&r<.36)outer=std::max(outer,double(q.r));
        }
        std::printf("Signal %.2f cells, core %.6f, rim %.6f, integrated %.6f\n",rad,inner,outer,dose);
        assert(inner>0 && outer<inner*.18);
        return dose;
    };
    double single=run(1);
    assert(run(2.45f)>single);
}
static void darkScan(){
    int w=1536,h=128;
    auto sample=[&](int seed,float grain){
        Look l;l.stock=1;l.halation=0;l.grain=grain;l.seed=seed;
        V a(w*h*3,0.f);std::vector<uint8_t> pic(w*h*4);int x,y;
        gc::negative(a,w,h,l,gc::kStocks[1],1,2,pic.data(),&x,&y);
        return pic;
    };
    auto a=sample(42,1),b=sample(43,1);
    assert(a==sample(42,1) && a!=b);
    assert(sample(42,0)==sample(43,0));
    double sum=0,ss=0;
    for(int i=0;i<w*h;i++){float x=a[4*i+1];sum+=x;ss+=x*x;}
    double mu=sum/(w*h),sd=std::sqrt(ss/(w*h)-mu*mu);
    assert(sd>1. && sd<22. && mu<40);
    double xy=0;
    for(int j=0;j<h;j++)for(int i=1;i<w;i++){
        int k=4*(w*j+i)+1;
        xy+=(a[k]-mu)*(a[k-4]-mu);
    }
    double rho=xy/(h*(w-1)*sd*sd);
    assert(rho>.25 && rho<.99);
    std::printf("1536px shadow autocorrelation at 1 px %.5f\n",rho);
    std::printf("Dark scan seed reproducibility and OFF, G mean %.3f, sd %.3f\n",mu,sd);
}

static void boundedFit(){
    BeamField::Fringe f{};
    assert(BeamField::estimate(f).weight==0);
    f.support=1;
    for(int mask=0;mask<65536;mask++){
        for(int k=0;k<16;k++)f.feature[k]=((mask>>k)&1?1.f:-1.f)*(k==2||k==3?.75f:2.5f);
        auto est=BeamField::estimate(f);
        float s=0;
        assert(est.weight>=0&&est.weight<=1);
        for(int j=0;j<10;j++){
            // Exercise all corners of the feature box, including colour fallback.
            float v=est.flux[j];
            float limit=j<5?.08f:.04f;
            assert(v>=0&&v<=limit+1.e-6f);s+=v;
        }
        assert(s<=.128001f);
        f.feature[2]=2.5f;
        assert(BeamField::estimate(f).weight==0);
    }
    std::puts("Broadband bounds and narrowband fallback OK");
}
int main(){
    boundedFit();
    partialEmitter();distantSignal();darkScan();
    psf();isolated();unresolvedEmitter();stock();evidence();highlightDetail();
    std::puts("PASS");
}
