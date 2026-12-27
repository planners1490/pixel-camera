// clang++ -std=c++17 -O3 tools/stock_test.cpp -o /tmp/stock && /tmp/stock
#include "../app/src/main/cpp/grain_core.cpp"
#include <cassert>
#include <fstream>
#include <sstream>
using namespace gc;
int main(){
    // Sample the discrete response, including subpixel diffusion at 6K.
    const int w=6144,h=8;
    float ppm=w/36.f;
    std::ifstream f("tools/fit/stocks/mtf.csv");
    std::string row;
    std::getline(f,row);
    double ss[4]={};int n=0;
    std::vector<float> a(w*h),b,tmp;
    while(std::getline(f,row)){
        std::replace(row.begin(),row.end(),',',' ');
        std::istringstream s(row);
        double freq,ref;s>>freq;
        if(freq<4) continue;
        double k=2*M_PI*freq/ppm;
        for(int c=0;c<4;c++){
            s>>ref;
            for(int x=0;x<w;x++) a[x]=.001*std::cos(k*x);
            for(int y=1;y<h;y++) std::copy_n(a.data(),w,a.data()+y*w);
            stockMtf(a,b,tmp,w,h,ppm,c);
            double sum=0,den=0;
            for(int x=80;x<w-80;x++){
                double q=.001*std::cos(k*x);
                sum+=q*a[x];den+=q*q;
            }
            double measured=sum/den*(c==3?1-IR_HAL:1);
            ss[c]+=(measured-ref)*(measured-ref);
        }
        ++n;
    }
    assert(n>45);
    for(int c=0;c<4;c++){
        printf("Discrete direct MTF RMSE %s, %d frequencies: %.6f\n",c==0?"5219 R":c==1?"5219 G":c==2?"5219 B":"HIE (direct component only)",n,sqrt(ss[c]/n));
        assert(sqrt(ss[c]/n)<.02);
    }
    for(bool t:{false,true}){
        auto& film=printer(t);
        float last=-1;
        for(int i=-96;i<=96;i++){
            float v=.18f*std::exp2(i/12.f),p[]={v,v,v};
            for(auto& x:p) x*=film.reference;
            film.expose(p);
            for(int c=0;c<3;c++)p[c]=film.amount(c,std::log2(p[c]/.18f));
            film.neg(p);film.positive(p);
            float y=.229f*p[0]+.692f*p[1]+.079f*p[2];
            if(i==0){
                printf("stock %d mid-grey %.6f %.6f %.6f\n",t,p[0],p[1],p[2]);
                for(float q:p)assert(std::abs(q-.18)<.005);
            }
            assert(y>=last-.0001); last=y;
        }
    }
    printf("NIR fraction %.6f\n",irShare[0][0]);
    float prev=0;
    for(int i=-96;i<=96;i++){
        float d=hieD(i/12.f);assert(d>=prev-.0001f);prev=d;
    }
    for(int stock=0;stock<4;stock++){
        std::vector<uint8_t> lut(33*33*33*4);
        filmPreview(lut.data(),stock);
        for(size_t i=3;i<lut.size();i+=4)assert(lut[i]==255);
        Look l;l.stock=stock;l.ev100=12;l.rotation=90;l.noiseSd=0;
        auto frame=[&]{
            int ow,oh;
            std::vector<float> rgb(256*128*3,.18f);
            for(int i=0;i<256*128;i++)if(i%256<64)rgb[i*3]=1.9f;
            std::vector<uint8_t> out(256*128*4);
            developRGB(rgb,256,128,l,out.data(),&ow,&oh);
            assert(ow==128 && oh==256);
            for(float v:rgb)assert(std::isfinite(v));
            if(stock==2)for(size_t i=0;i<rgb.size();i+=3)assert(rgb[i]==rgb[i+1]&&rgb[i]==rgb[i+2]);
            return out;
        };
        auto first=frame();assert(first==frame());l.seed++;assert(first!=frame());
        l.grain=0;first=frame();l.seed++;assert(first==frame());
        if(stock!=3){l.halation=0;assert(first!=frame());}
        printf("stock %d preview, grain, deterministic seeds, rotation, finite values PASS\n",stock);
    }
}
