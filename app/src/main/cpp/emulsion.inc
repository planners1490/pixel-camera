// Autocovariance of a continuous white process blurred by a Gaussian of
// sigma s, integrated over a square pixel. In one dimension it is the
// triangular pixel autocorrelation convolved with exp(-x²/(4s²)).
// A second difference of the double antiderivative gives the exact integral.
namespace {
double cloudCovariance(double s,double lag){
    if(s<1.e-5)return lag==0?1:0;
    auto primitive=[s](double x){
        double u=x/(2*s);
        return std::sqrt(M_PI)*s*x*std::erf(u)+2*s*s*std::exp(-u*u);
    };
    return primitive(lag-1)+primitive(lag+1)-2*primitive(lag);
}

// Factor the sampled covariance, including all spectral aliases. A sampled
// Gaussian at pixel centres alone loses the adjacent-pixel covariance of
// grains smaller than one pixel. Normalize the synthesis kernel by energy.
std::vector<float> cloudKernel(float sigma){
    constexpr int n=256;
    if(sigma<1.e-5f)return {1.f};
    int length=int(std::ceil(1+10*sigma));
    int r=int(std::ceil(7+4*sigma));
    std::vector<double> spectrum(n),cov(length+1);
    for(int j=0;j<=length;j++)cov[j]=cloudCovariance(sigma,j);
    for(int f=0;f<n;f++){
        double u=M_PI*(f+.5)/n;
        double value=cov[0];
        for(int j=1;j<=length;j++)value+=2*cov[j]*std::cos(u*j);
        spectrum[f]=std::sqrt(std::max(0.,value));
    }
    std::vector<float> taps(2*r+1);
    for(int j=0;j<=r;j++){
        double q=0;
        for(int f=0;f<n;f++)q+=spectrum[f]*std::cos(M_PI*(f+.5)*j/n);
        taps[r+j]=taps[r-j]=float(q);
    }
    // A hard truncation at 3 sigma can spoil the small negative taps
    // near the Nyquist limit. Select the shortest support that preserves
    // the first five correlations to 1 ppm, including subpixel clouds.
    for(int half=1;half<=r;half++){
        double sq=0,err=0;
        for(int i=-half;i<=half;i++)sq+=double(taps[r+i])*taps[r+i];
        for(int lag=1;lag<=5;lag++){
            double acf=0;
            for(int i=-half;i<=half-lag;i++)acf+=double(taps[r+i])*taps[r+i+lag];
            double ref=lag<=length?cov[lag]/cov[0]:0.;
            err=std::max(err,std::abs(acf/sq-ref));
        }
        if(err<1.e-6 || half==r){
            std::vector<float> out(taps.begin()+r-half,taps.begin()+r+half+1);
            for(float& v:out)v/=std::sqrt(sq);
            return out;
        }
    }
    return {1.f};
}

// Generate the noise outside the gate as well. Clamping the field at the
// frame boundary would increase the grain variance along all four edges.
void clouds(std::vector<float>& field,int w,int h,uint32_t salt,float sigma,
            std::vector<float>& tmp){
    auto taps=cloudKernel(sigma);
    const int r=int(taps.size()/2);
    tmp.resize((size_t)w*(h+2*r));
    parallelFor(h+2*r,[&](int y){
        std::vector<float> src(w+2*r);
        for(int x=0;x<w+2*r;x++){
            float u=0;
            for(unsigned k=0;k<4;k++)u+=urand(uint32_t(x-r),uint32_t(y-r),salt+k);
            src[x]=(u-2)*1.73205081f;
        }
        float* __restrict row=tmp.data()+(size_t)y*w;
        for(int x=0;x<w;x++)row[x]=src[x+r]*taps[r];
        for(int j=1;j<=r;j++){
            float q=taps[r+j];
            for(int x=0;x<w;x++)row[x]+=q*(src[x+r-j]+src[x+r+j]);
        }
    });
    parallelFor(h,[&](int y){
        float* __restrict dst=field.data()+(size_t)y*w;
        const float* row=tmp.data()+(size_t)(y+r)*w;
        for(int x=0;x<w;x++)dst[x]=row[x]*taps[r];
        for(int j=1;j<=r;j++){
            float q=taps[r+j];
            const float* a=tmp.data()+(size_t)(y+r-j)*w;
            const float* b=tmp.data()+(size_t)(y+r+j)*w;
            for(int x=0;x<w;x++)dst[x]+=q*(a[x]+b[x]);
        }
    });
}

// Compute the variance after a 48 um circular aperture from the identical
// synthesis kernel and the fractional pixel coverage of the disk.
float apertureGain(float ppm,float sigma){
    float radius=.024f*ppm;
    if(radius<.56419f)return 1.772454f*radius;
    auto kernel=cloudKernel(sigma);
    int r=int(std::ceil(radius+.5f)),s=int(kernel.size()/2);
    int n=2*(r+s)+1;
    std::vector<double> acc(n*n);
    double area=0;
    for(int y=-r;y<=r;y++)for(int x=-r;x<=r;x++){
        int count=0;
        for(int j=0;j<16;j++)for(int i=0;i<16;i++){
            float dx=x+(i-7.5f)/16,dy=y+(j-7.5f)/16;
            count+=dx*dx+dy*dy<=radius*radius;
        }
        area+=count;
        for(int j=0;j<=2*s;j++)for(int i=0;i<=2*s;i++)
            acc[(y+r+j)*n+x+r+i]+=count*kernel[i]*kernel[j];
    }
    double v=0;
    for(double x:acc)v+=x*x;
    return float(area/std::sqrt(v));
}
}
