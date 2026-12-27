// Measure a sub-contrast point response. Includes multiple-bounce return,
// downsampling, interpolation, and spatial development at 36 mm image width.
#include "../app/src/main/cpp/grain_core.cpp"
#include <cassert>
#include <fstream>
#include <sstream>
using namespace gc;
static void measure(bool hie,int w) {
    const int h=hie?513:65,x0=w/2,y0=h/2;
    const size_t n=(size_t)w*h;
    float ppm=w/36.f;
    std::vector<float> a(n),b,tmp,halo;
    constexpr float amp=.0001f;
    a[(size_t)y0*w+x0]=amp;
    const int step=std::max(1,(w+1727)/1728);
    if(hie) {
        // Average subpixel placements in a decimation cell relative to each
        // point. This is a small-signal MTF check, not a resolution chart.
        std::vector<double> mean(w);
        for(int j=0;j<step;j++){
            halo.assign(n,0.f);
            halo[(size_t)y0*w+x0+j]=1;
            const float all=1;
            returnLight(halo,w,h,1,ppm,hieSupport(),&all);
            for(int y=0;y<h;y++)for(int x=0;x<w-j;x++)mean[x]+=halo[y*w+x+j]/step;
        }
        stockMtf(a,b,tmp,w,h,ppm,3);
        halo.assign(mean.begin(),mean.end());
    } else krMtf(a,b,tmp,w,h,ppm);
    std::vector<double> direct(w);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++)direct[x]+=a[(size_t)y*w+x]/amp;
    std::ifstream in(hie?"tools/fit/stocks/mtf.csv":"tools/fit/kr_mtf.csv");
    std::string row;std::getline(in,row);
    double s=0,peak=0,e2=0;int m=0;
    while(std::getline(in,row)){
        std::replace(row.begin(),row.end(),',',' ');
        std::istringstream fields(row);
        double f,ref;fields>>f;
        for(int i=0;i<(hie?4:1);i++) fields>>ref;
        if(f>ppm*.49)continue;
        double xfer=0,spread=0;
        for(int x=0;x<w;x++){
            double c=cos(2*M_PI*f*(x-x0)/ppm);
            xfer+=c*direct[x];
            if(hie)spread+=c*halo[x];
        }
        double value=hie?(1-IR_HAL)*xfer+IR_HAL*spread:xfer;
        double e=value-ref;
        if(w==6144)printf("sample %s %.6f %.6f %.6f %.6f %.6f\n",hie?"HIE":"KR",f,ref,value,xfer,spread);
        s+=e*e;++m;peak=std::max(peak,std::abs(e));e2+=std::pow((hie?1-IR_HAL:1)*xfer-ref,2);
    }
    printf("%s native %d px %d frequencies total RMSE %.6f peak %.6f direct-only RMSE %.6f\n",hie?"HIE":"KR",w,m,sqrt(s/m),peak,sqrt(e2/m));
    assert(m>=(hie?46:70) && sqrt(s/m)<.007 && peak<.014);
}
int main(){
    for(int w:{2048,4096,6144}){
        measure(false,w);
        measure(true,w);
    }
}
