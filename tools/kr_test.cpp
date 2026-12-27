// clang++ -O3 -std=c++17 tools/kr_test.cpp -o /tmp/kr_test && /tmp/kr_test
#include "../app/src/main/cpp/grain_core.cpp"
#include <cassert>
using namespace gc;
int main(){
    for(int c=0;c<3;c++){
        float last=4;
        for(int j=-2500;j<=1500;j++){
            float d=krCurveD(c,j*.001f);
            assert(d<=last+.000001f && d>=kKrDmin[c]-.00001f);
            last=d;
        }
        for(int i=0;i<kKrCurveN;i++)
            assert(std::abs(krCurveD(c,(i-862)*.002f)-kKrCurveD[i][c])<.00001f);
    }
    float grey[3]={.18f,.18f,.18f};
    krExpose(grey);
    for(int c=0;c<3;c++){
        assert(std::abs(grey[c]-.18f)<.00001f);
        grey[c]=krDye(c,krCurveD(c,0));
    }
    scanner().scan(grey);
    for(float v:grey) assert(std::abs(v-.18f)<.00001f);
    printf("4203 density samples, monotonic curves, neutral grey: PASS\n");
    const int w=4096,h=16;
    float ppm=w/36.f;
    std::vector<float> a(w*h),b,tmp;
    double ss=0;
    const double ref[]={1.10,1.154,1.20,1.228,1.223,1.08,.92,.681,.456,.309};
    int j=0;
    for(double f:{2.5,4.,6.,8.,10.,15.,20.,30.,40.,50.}){
        double k=2*M_PI*f/ppm;
        for(int i=0;i<w*h;i++) a[i]=1+.001*std::cos(k*(i%w));
        krMtf(a,b,tmp,w,h,ppm);
        double num=0,den=0;
        for(int x=64;x<w-64;x++){
            double t=.001*std::cos(k*x);
            num+=t*(a[x]-1); den+=t*t;
        }
        double e=num/den-ref[j++];
        printf("%5.1f cycles/mm   model %.4f  E-88 ~%.3f\n",f,num/den,ref[j-1]);
        ss+=e*e;
    }
    printf("MTF RMSE %.5f\n",sqrt(ss/j));
    assert(sqrt(ss/j)<.025);
    for(int width:{2048,4096,6144}){
        float ppm=width/36.f,gs=.007f*ppm,rad=.024f*ppm;
        int n=1024;
        a.resize(n*n); b.resize(n*n);
        clouds(a,n,n,3016,gs,tmp); clouds(b,n,n,3020,gs,tmp);
        double sum=0,sq=0,count=0;
        double mask[13][13]={};
        for(int v=-6;v<=6;v++)for(int u=-6;u<=6;u++)
            for(int y=0;y<40;y++)for(int x=0;x<40;x++){
                double dx=u+(x-19.5)/40,dy=v+(y-19.5)/40;
                mask[v+6][u+6]+=dx*dx+dy*dy<rad*rad;
            }
        for(int y=10;y<n-10;y+=5)for(int x=10;x<n-10;x+=5){
            double m=0,num=0;
            for(int v=-6;v<=6;v++)for(int u=-6;u<=6;u++){
                int i=(y+v)*n+x+u;
                double q=mask[v+6][u+6];
                m+=q*(.96*a[i]+.28*b[i]);num+=q;
            }
            m/=num;sum+=m;sq+=m*m;count++;
        }
        double rms=sqrt(sq/count-pow(sum/count,2))*apertureGain(ppm,gs)*.010;
        assert(std::abs(rms-.01)<.0004);
        printf("48um disk RMS (%d pixels, fractional mask) %.6f D\n",width,rms);
    }
    std::vector<uint8_t> cube(33*33*33*4);
    slidePreview(cube.data());
    for(size_t i=3;i<cube.size();i+=4) assert(cube[i]==255);
    setenv("FIXGAIN","1",1);
    Look l; l.stock=3; l.rotation=90; l.noiseSd=0;
    auto frame=[&]{
        int ow,oh;
        std::vector<float> rgb(256*128*3,.18f);
        std::vector<uint8_t> out(256*128*4);
        developRGB(rgb,256,128,l,out.data(),&ow,&oh);
        assert(ow==128 && oh==256);
        return out;
    };
    auto first=frame(); assert(first==frame()); l.seed++;assert(first!=frame());
    l.grain=0;first=frame();l.seed++;assert(first==frame());
    printf("Cube, rotation, independent frame seeds and zero grain: PASS\n");
}
