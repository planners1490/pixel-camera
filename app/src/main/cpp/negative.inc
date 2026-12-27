// Scene-linear Rec.2020 -> integrated layer exposures -> negative -> print.
#include "halation_800.inc"
namespace {
#include "neg_data.inc"
void krDiffuse(float*,int,int,float,std::vector<float>&);

template<int C>
float face(const float* p,const float (*table)[C],float* layers){
    int k=p[1]>p[0]?1:0;
    if(p[2]>p[k]) k=2;
    float peak=std::max(p[k],1e-10f);
    float x=32*std::clamp(p[(k+1)%3]/peak,0.f,1.f);
    float y=32*std::clamp(p[(k+2)%3]/peak,0.f,1.f);
    int i=std::min(31,int(x)),j=std::min(31,int(y));
    auto t=table+1089*k+33*j+i;
    x-=i; y-=j;
    auto get=[&](int c){
        return peak*((1-y)*((1-x)*t[0][c]+x*t[1][c])+y*((1-x)*t[33][c]+x*t[34][c]));
    };
    if(layers) for(int c=0;c<3;c++) layers[c]=get(c);
    if constexpr(C==4) return get(3);
    return 0;
}

constexpr float exposureFaces[][3]={
#include "kr_exposure.inc"
};
#include "scene_light.inc"

template<int N,int C>
float sampleCurve(const float (&a)[N][C],int c,float t){
    t=std::clamp(t,0.f,float(N-1));
    int i=std::min(int(t),N-2);
    return a[i][c]+(t-i)*(a[i+1][c]-a[i][c]);
}

// Beer-Lambert integration in nonnegative receptor space. Negative ->
// log10 paper exposure. RA-4 or K-14 -> D50 XYZ, Bradford -> Display P3.
// For q=log10(sum_i w_i 10^(-a.D_i)), d²q/da_k²=ln(10)*Var_q(D_ik).
// Carry that curvature at each node. Subtract the leading interpolation
// error along each axis. Mixed linear terms are already exact trilinearly.
struct Transmission {
    static constexpr int n=41;
    struct Node { float axis[3][4]; };
    Node grid[n*n*n];
    float step,origin;
    const float (*viewer)[3];
    template<size_t N>
    Transmission(const float (&bands)[N][6],float spacing,const float (*toP3)[3]):
        step(spacing),origin(toP3?0.f:-.15f),viewer(toP3){
        float t[3][n][N];
        for(int c=0;c<3;c++) for(int i=0;i<n;i++) for(size_t j=0;j<N;j++)
            t[c][i][j]=std::pow(10.f,-(origin+step*i)*bands[j][c]);
        parallelFor(n,[&](int z){
            for(int y=0;y<n;y++) for(int x=0;x<n;x++){
                double sum[3]={},avg[3][3]={},sq[3][3]={};
                for(size_t j=0;j<N;j++){
                    double l=t[0][x][j]*t[1][y][j]*t[2][z][j];
                    for(int c=0;c<3;c++){
                        double v=l*bands[j][c+3];
                        sum[c]+=v;
                        for(int k=0;k<3;k++){
                            double a=bands[j][k];
                            avg[c][k]+=a*v;
                            sq[c][k]+=a*a*v;
                        }
                    }
                }
                Node& cell=grid[(z*n+y)*n+x];
                for(int c=0;c<3;c++){
                    auto* a=cell.axis[c];
                    a[0]=float(std::log10(std::max(sum[c],1e-20)));
                    for(int k=0;k<3;k++){
                        const double mean=avg[c][k]/sum[c];
                        a[k+1]=float(1.1512925465*step*step*(mean*mean-sq[c][k]/sum[c]));
                    }
                }
            }
        });
    }
    void operator()(float* p)const{
        float f[3];int i=0;
        for(int c=2;c>=0;c--){
            float v=std::clamp((p[c]-origin)/step,0.f,float(n-1));
            int k=std::min(n-2,int(v));
            f[c]=v-k;i=i*n+k;
        }
        auto mix=[](float a,float b,float t){return a+(b-a)*t;};
        float g[]={1,f[0]*(1-f[0]),f[1]*(1-f[1]),f[2]*(1-f[2])};
        float flux[3];
        for(int c=0;c<3;c++){
            float q=0;
            for(int k=0;k<4;k++){
                auto row=[&](int j){return mix(grid[j].axis[c][k],grid[j+1].axis[c][k],f[0]);};
                auto plane=[&](int j){return mix(row(j),row(j+n),f[1]);};
                q+=g[k]*mix(plane(i),plane(i+n*n),f[2]);
            }
            if(viewer)flux[c]=std::exp(2.302585093f*q);
            else p[c]=q;
        }
        if(viewer) for(int c=0;c<3;c++)
            p[c]=viewer[c][0]*flux[0]+viewer[c][1]*flux[1]+viewer[c][2]*flux[2];
    }
};

const Transmission& paperViewer(){
    // E-4070 RA-4 reflection density includes the return optical path.
    static const Transmission paper(ra4Bands,.0875f,ra4ToP3);
    return paper;
}

// Empirical interlayer term of the negative, not a change to the published
// spectral sensitivities. Bounded in stops and identically zero on a grey strip.
// Fitted against two scenes, shrink the weaker blue term towards zero.
inline void goldInteraction(float* v){
    float rg=v[0]-v[1],rb=v[0]-v[2],bg=v[2]-v[1];
    float w=1/std::sqrt(1+(rg*rg+rb*rb+bg*bg)/18);
    v[0]+=.10f*w*(rg+rb);
    v[2]+=.06f*w*bg;
}

// Effective cross-layer response in stops. Kept the directions stable
// across four held-light fits and shrunk their magnitude. Cannot identify
// chemistry separately from the lab's scanner on these positive targets.
// The three 21-step neutral Cs41 strips are exactly invariant.
inline void tungstenInteraction(float* v){
    float rg=v[0]-v[1],rb=v[0]-v[2],gb=v[1]-v[2];
    float w=1/std::sqrt(1+(rg*rg+rb*rb+gb*gb)/18);
    v[0]-=.08f*w*rb;
    v[1]+=.20f*w*gb;
    v[2]-=.16f*w*rb;
}

inline void logExposure(float* p,bool tungsten){
    for(int c=0;c<3;c++) p[c]=std::log2(std::max(p[c],1e-9f)/.18f);
    if(tungsten) tungstenInteraction(p); else goldInteraction(p);
}
struct Printer {
    bool tungsten;
    Transmission neg;
    float mid[3];
    // Chart coordinates and the camera meter have different origins.
    // At infinity H_g = b K / EI (lux seconds), with b=.728, K=12.5.
    // Reference log H from E-7022 and the 800T Cs41 sensitometric chart.
    const float reference;
    static float scale(bool t){
        const float exposure=.728f*12.5f/(t?800.f:200.f);
        return exposure/std::pow(10.f,t?-1.535f:-1.14f);
    }
    float amount(int c,float ev)const{
        // The 800T Cs41 graph is already indexed by camera stops. Its EI
        // and contrast must not be applied a second time.
        return tungsten?sampleCurve(cs41Amount,c,64+8*ev):
                        sampleCurve(goldAmount,c,64+8*ev);
    }
    Printer(bool t):tungsten(t),neg(t?cs41Bands:goldBands,.075f,nullptr),reference(scale(t)){
        for(int c=0;c<3;c++) mid[c]=amount(c,std::log2(reference));
        neg(mid);
    }
    void expose(float* p)const{
        if(tungsten) face(p,lampFace,p); else face(p,dayFace,p);
    }
    float printExposure(int c,float logFlux)const{
        return ra4Timing[0][c]+logFlux-mid[c];
    }
    float printDye(int c,float e)const{
        return sampleCurve(ra4Amount,c,(3+e)*64);
    }
    void positive(float* p)const{
        for(int c=0;c<3;c++) p[c]=printDye(c,printExposure(c,p[c]));
        paperViewer()(p);
    }
};
const Printer& printer(bool t){
    if(t){static const Printer lamp(true);return lamp;}
    static const Printer day(false);return day;
}

// A nonnegative PSF for optical flux. A sampled narrow Gaussian nearly
// collapses to an identity at small image sizes. Solve the discrete second
// moment instead, so that its RMS radius in the film plane is preserved.
std::vector<float> printTaps(float sigma){
    int r=std::max(1,int(std::ceil(3.5f*sigma)));
    std::vector<float> taps(2*r+1);
    double lo=0,hi=1;
    for(int pass=0;pass<28;pass++){
        double q=.5*(lo+hi),s=1,m=0;
        for(int i=1;i<=r;i++){
            double v=std::pow(q,i*i);
            m+=2*i*i*v; s+=2*v;
        }
        if(m/s<sigma*sigma) lo=q; else hi=q;
    }
    double k=.5*(lo+hi),sum=0;
    for(int i=-r;i<=r;i++) sum+=taps[i+r]=float(std::pow(k,i*i));
    for(float& t:taps) t/=float(sum);
    return taps;
}
void opticalBlur(float* d,int w,int h,float sigma,std::vector<float>& tmp){
    if(sigma<=0) return;
    auto taps=printTaps(sigma);
    separable(d,w,h,taps,tmp);
}

// Density-domain MTF fitted to the 5219 and HIE sheets.
void stockMtf(std::vector<float>& a,std::vector<float>& b,std::vector<float>& tmp,
              int w,int h,float ppm,int channel){
    const float* m=transfer[channel];
    b=a;
    krDiffuse(a.data(),w,h,m[1]*.001f*ppm,tmp);
    krDiffuse(b.data(),w,h,m[2]*.001f*ppm,tmp);
    for(size_t i=0;i<a.size();i++) a[i]=b[i]+m[0]*(a[i]-b[i]);
    b=a;
    gaussBlur(b.data(),w,h,m[4]*.001f*ppm,tmp);
    for(size_t i=0;i<a.size();i++){
        float d=a[i]-b[i];
        a[i]+=m[3]*d/std::sqrt(1+16*d*d);
    }
}


// A negative broad component approximates development adjacency, while a
// positive one captures the longer correlations in chromatic fluctuations.
// Form the integrated, unit-DC kernels before mixing. Normalize the mixed
// driver by energy: both lobes respond to the same stochastic exposure.
std::vector<float> scanKernel(float sigma,float radius,float mix){
    auto a=cloudKernel(sigma);
    auto b=cloudKernel(radius);
    std::vector<float> taps(std::max(a.size(),b.size()),0.f);
    auto add=[&](const std::vector<float>& kernel,float gain){
        float total=0.f;
        for(float v:kernel) total+=v;
        size_t start=(taps.size()-kernel.size())/2;
        for(size_t i=0;i<kernel.size();i++) taps[start+i]+=gain/total*kernel[i];
    };
    add(a,1.f-mix);
    add(b,mix);
    float energy=0.f;
    for(float v:taps) energy+=v*v;
    float inv=1.f/std::sqrt(energy);
    for(float& v:taps)v*=inv;
    return taps;
}

// Fuse both correlation lengths in the same two passes. Use the same
// grain coordinates outside the frame as clouds(), without edge clamping.
void scanClouds(std::vector<float>& field,int w,int h,uint32_t salt,float sigma,
                float radius,float mix,std::vector<float>& tmp){
    if(std::abs(mix)<1.e-6f){
        clouds(field,w,h,salt,sigma,tmp);
        return;
    }
    const auto taps=scanKernel(sigma,radius,mix);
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

void negative(std::vector<float>& rgb,int w,int h,const Look& look,const Stock& st,
              float gain,float sceneEV,uint8_t* out,int* ow,int* oh){
    size_t N=(size_t)w*h;
    float ppm=std::max(w,h)/36.f;
    const auto& film=printer(st.tungsten);
    const bool t=film.tungsten;
    const SceneLight light(look,sceneEV);
    const auto& proj=paperViewer();
    TungstenReturn extra;
    if(t)extra.build(rgb.data(),w,h,look,gain,sceneEV);
    std::vector<uint8_t> participation;
    if(extra.active())participation.resize(N);
    std::vector<float> tmp;
    cleanShadows(rgb,w,h,ppm,1.5f,.18f,12,8,tmp,look.noiseSd);
    gain*=film.reference;
    float filter[]={gain*std::exp2(.08f*look.warmth),gain*std::exp2(-.08f*look.tint),gain*std::exp2(-.08f*look.warmth)};
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++){
            float* p=&rgb[((size_t)y*w+x)*3];
            for(int c=0;c<3;c++) p[c]*=filter[c];
            light.expose(p);
        }
    });
    if(look.halation>0){
        Halation hm;
        hm.baseMm=t?.14f:.13f;
        hm.albedo=t?.3f:.06f;
        hm.plate=t?.5f:.08f;
        if(t){
            // Different return distances by band. The 800T booth
            // fixture and independent night scans constrain the mixture.
            hm.nearFraction=tun("T_NEAR",.79f);
            hm.shortNear=tun("T_NEAR_G",.915f);
            hm.nearMm=tun("T_SIGMA",.048f);
            hm.lobe=tun("T_LOBE",1.25f);
        }
        // Return energy drops towards short wavelengths. Apply independently
        // to each effective band before the nonlinear development curves.
        float fraction[]={t?tun("T_R",.098f):.009f,t?tun("T_G",.066f):.003f,t?tun("T_B",.012f):.001f};
        for(float& f:fraction){f*=look.halation; f/=1+f;}
        returnLight(rgb,w,h,3,ppm,hm,fraction);
    }
    const float shield=tun("HR_SHIELD",.212f);
    const float greenSlope=tun("HR_OG",.095f);
    const float crossBlue=tun("HR_XB",.205f);
    const float blueSlope=tun("HR_OB",2.23f);
    const float neutral=tun("HR_NTR",.12f);
    const float lineLimit=tun("HR_KNEE",.78f);
    const float lineHead=tun("HR_MAX",.875f);
    const float lineLoss=tun("HR_SHORT",31.f);
    const float lineGreen=tun("HR_GREEN",3.1f);
    const float inhibition=tun("HR_INH",.24f);
    const float high=tun("HR_HIGH",1.225f);
    const float scanner=tun("HR_WHITE",1.06f);
    // Residual field-wide veiling inferred independently of the narrow return
    // PSF. Preserve a uniform input and cap the influence of reconstructed HDR.
    float veil=t?0.f:.025f*std::clamp(look.halation,0.f,2.f);
    float field[3]={};
    if(veil>0){
        double sum[3]={};
        for(size_t i=0;i<N;i+=7)for(int c=0;c<3;c++) sum[c]+=std::min(6.f,rgb[3*i+c]);
        for(int c=0;c<3;c++) field[c]=float(sum[c]/((N+6)/7));
    }
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++){
            float* p=&rgb[3*((size_t)y*w+x)];
            if(veil>0) for(int c=0;c<3;c++) p[c]+=veil*(field[c]-std::min(p[c],6.f));
            // Long-wavelength dose acts before the emulsion curves. The
            // effective interlayer term is bounded by its fraction of the
            // local exposure. No activity outside the optical support.
            if(extra.active()){
                auto b=extra.at(x,y);
                if(b.r>0){
                    // The colour of a saturated core is censored. A long-wave
                    // skirt and a concentrated return jointly constrain the
                    // blue-sensitive layer in the luminous core.
                    if(b.line>0){
                        float confidence=tRamp(b.line,.004f,.050f)*tRamp(p[1],.004f,.045f);
                        // Bound the inferred component for HDR pixels whose
                        // direct exposure already exceeds the sensor white.
                        float blue=std::clamp(p[2],0.f,1.f);
                        float loss=confidence*blue*(1.f-1.f/(1.f+lineLoss*blue));
                        p[1]+=loss*lineGreen;
                        p[2]-=loss;
                    }
                    p[0]+=b.r;
                    float f=std::min(1.f,b.r/std::max(.003f,p[0]));
                    float strong=tRamp(b.r,.085f,1.15f)*(1.f-tRamp(b.g,.01f,.05f));
                    strong*=1.f-.20f*tRamp(p[1],.25f,.62f);
                    float coupling=inhibition+.14f*tRamp(b.g,.002f,.009f)+high*strong;
                    coupling-=shield*b.oblique/std::max(.012f,b.r);
                    p[1]=(p[1]+b.g)*std::exp(-coupling*f);
                    // Fit the unrecovered short-wave exposure only in dark
                    // areas. For high blue exposures constrain the additional
                    // cross inhibition to the oblique return of a broad source.
                    // Saturation of the direct response damps the coupling.
                    float oblique=tRamp(b.oblique,.006f,.17f)/(1.f+b.r*b.r/.145f);
                    float bright=tRamp(p[2],.155f,.34f);
                    float fill=b.b*(1.f-tRamp(p[2],.065f,.21f));
                    p[1]*=std::exp(-f*greenSlope*oblique*bright);
                    p[1]+=neutral*fill;
                    p[0]+=neutral*fill;
                    // A partial narrowband return has less blue overlap.
                    // Preserve the scanner shoulder at high line dose.
                    float leak=1.f-.70f*tRamp(b.line,.01f,.095f)*(1.f-tRamp(b.line,.06f,.16f));
                    p[2]+=.087f*b.g*leak+fill;
                    // Short-wave cross inhibition in the red-exposed zone.
                    p[2]*=std::exp(-f*(crossBlue*tRamp(b.r,.06f,.45f)+blueSlope*oblique*bright));
                    participation[size_t(y)*w+x]=uint8_t(std::lround(255.f*f));
                }
            }
            logExposure(p,t);
        }
    });
    std::vector<TungstenReturn::Beam>().swap(extra.map);
    std::vector<float> a(N),b(N),shared(N);
    // CS-413, 5456px scan. A 5.2 um effective width includes sampling.
    // Split remaining variance equally across dye and printing optics.
    float gs=(t?.0034f:.0065f)*ppm;
    float scale=look.grain*apertureGain(ppm,gs);
    // Finite scanner sampling adds an output-space aperture. Broaden
    // the grain source, never the image detail or the measured optics.
    float coarse=t?(1.f-tRamp(ppm,38.f,96.f)):0.f;
    float aperture=tun("GR_AP",.73f)*std::sqrt(coarse);
    // Effective acutance of the scan around marginal sampling of 24 um
    // structure. Fit to dark scan DoG amplitude and lag correlations.
    // This is an empirical transfer of the random fields only: the dye
    // response and the scene MTF remain independent of the scan profile.
    const float span=.024f*ppm;
    const float restore=t?tRamp(span,.88f,1.10f)*(1.f-tRamp(span,1.10f,1.60f)):0.f;
    const float apertureY=aperture*(1.f-.50f*restore);
    // At a dense scan the resolved dye fluctuations are finer than
    // the print aperture. Preserve the measured exposure variance.
    float dyeSigma=gs*(1.f-tun("GR_FINE",.28f)*tRamp(ppm,84.f,144.f));
    float cloudSigma=t?std::hypot(dyeSigma,apertureY):gs;
    if(t)scale*=(1.f-tun("GR_LOSS",.21f)*coarse)*(1.f+.45f*restore);
    const float layerSigma=t?std::hypot(gs,apertureY):gs;
    float balance=1.f;
    if(t && scale>0 && cloudSigma!=layerSigma){
        // Correct the common field for the different RMS attenuation
        // under the print optics. In a separable field, the 2-D RMS
        // gain equals the variance gain along a single axis.
        const auto psf=printTaps(gs);
        auto gain=[&](float sigma){
            double g=0.;
            for(int i=0;i<int(psf.size());i++)
                for(int j=0;j<int(psf.size());j++)
                    g+=psf[i]*psf[j]*cloudCovariance(sigma,i-j);
            return g/cloudCovariance(sigma,0);
        };
        balance=float(gain(layerSigma)/gain(cloudSigma));
    }
    uint32_t salt=look.seed*32+(t?4400:4000);
    if(scale>0) clouds(shared,w,h,salt,cloudSigma,tmp);
    for(int c=0;c<3;c++){
        parallelFor(h,[&](int y){
            for(int x=0;x<w;x++){
                size_t i=(size_t)y*w+x;
                float ev=rgb[3*i+c];
                a[i]=film.amount(c,ev);
                // The fitted covariance already includes spectral overlap.
                float sd;
                if(t){
                    sd=sampleCurve(cs41Rms,c,64+8*ev);
                }else{
                    // LED-scan effective 48 um granularity converted to dye units.
                    // The shoulder beyond the measured scenes is an extrapolation.
                    constexpr float cloudRms[][3]={{.0055f,.0068f,.0080f},
                        {.0117f,.0116f,.0130f},{.0152f,.0152f,.0200f},
                        {.0125f,.0160f,.0205f},{.0115f,.0145f,.0170f},
                        {.0100f,.0120f,.0140f},{.0060f,.0075f,.0090f}};
                    float q=a[i]/goldAmount[128][c];
                    sd=sampleCurve(cloudRms,c,q<.05f?20*q:1+5*(q-.05f)/.95f);
                }
                rgb[3*i+c]=sd;
            }
        });
        if(t) stockMtf(a,b,tmp,w,h,ppm,c);
        else{
            // Effective Gold 200 spread from 473 sharp matched LED edges.
            // Remove scanner + cloud variance and assign half the lower-decile
            // residual variance to the negative. See scanner_psf.py.
            constexpr float spreadUm[]={11.f,6.7f,7.6f};
            opticalBlur(a.data(),w,h,.001f*spreadUm[c]*ppm,tmp);
        }
        if(scale>0) clouds(b,w,h,salt+4*(c+1),layerSigma,tmp);
        // LED densities already correlate via overlapping absorption bands.
        // Do not bake that same covariance into all three dye clouds again.
        constexpr float goldCommon[]={.38f,.17f,.38f};
        const float common=t?csClouds[0][c]:goldCommon[c];
        const float independent=std::sqrt(1-common*common);
        for(size_t i=0;i<N;i++){
            float& p=rgb[i*3+c];
            // Amounts are relative to base + fog. Permit fluctuations below
            // its mean without pinning half the shadow noise to zero.
            p=std::max(0.f,a[i])+scale*p*((common*balance)*shared[i]+independent*b[i]);
        }
    }
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++) film.neg(&rgb[3*((size_t)y*w+x)]);
    });
    // Both C-41 stocks expose RA-4 paper. Diffuse physical light before
    // development, not log exposure. No motion-picture print grain in paper.
    for(int c=0;c<3;c++){
        for(size_t i=0;i<N;i++) a[i]=std::exp(2.302585093f*rgb[3*i+c]);
        // Effective RMS 20.4 um at 6x enlargement. Printing and scanner
        // blur cannot be independently identified from the positive TIFF.
        opticalBlur(a.data(),w,h,.0034f*ppm,tmp);
        parallelFor(h,[&](int y){
            for(int x=0;x<w;x++){
                size_t i=(size_t)y*w+x;
                float e=film.printExposure(c,std::log10(std::max(1e-9f,a[i])));
                rgb[3*i+c]=film.printDye(c,e);
            }
        });
    }
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++){
            size_t i=size_t(y)*w+x;
            auto* p=rgb.data()+3*i;
            proj(p);
            if(!participation.empty() && participation[i]){
                // Endpoint of the scanned positive vs RA-4 paper white.
                // Only the shoulder exposed by the additional return changes.
                constexpr float headroom[]={.25f,.23f,.15f};
                float f=scanner*(participation[i]/255.f);
                float hot=tRamp(p[1],.19f,.49f)*tRamp(p[0]-p[2],.33f,.64f)
                          *(1.f-tRamp(p[2],.11f,.34f));
                for(int c=0;c<3;c++)
                    p[c]*=1+f*headroom[c]*std::clamp((p[c]-.26f)/.5f,0.f,1.f);
                if(hot>0 && p[0]>lineLimit){
                    // Soft red shoulder for the most saturated warm sources.
                    float range=lineHead-lineLimit;
                    float over=p[0]-lineLimit;
                    p[0]-=hot*std::min(1.f,1.35f*f)*over*over/(over+range);
                }
            }
        }
    });
    // Effective residual at the scan, not sensor read noise. Dense shadows
    // can have a nearly flat paper response even when the scan has texture.
    // Existing dye-cloud scratch planes can be reused after projection.
    if(t && scale>0){
        // Once the scanner aperture is resolved, the luminance and two
        // colour residuals have measurably different correlation lengths.
        // Transition over a full octave of scan densities. This is an
        // empirical scan response, not a PSF applied to scene content.
        const float resolved=tRamp(ppm,64.f,128.f);
        auto blend=[&](float a,float b){return a+(b-a)*resolved;};
        const float spread=blend(.00517f,tun("GR_WIDTH",.0063f));
        const float corrC=blend(.00672f,tun("GR_CHROM",.0036f));
        const float radiusY=tun("GR_YRAD",.010f);
        const float radiusC=tun("GR_CRAD",.024f);
        const float mixY=tun("GR_YMIX",-.52f)*resolved;
        const float mixR=tun("GR_RMIX",.46f)*resolved;
        const float mixB=tun("GR_BMIX",.335f)*resolved;
        const float exposureFloor=tun("GR_LIFT",.00307f);
        const float gray=blend(.00269f,tun("GR_Y",.00276f));
        const float longNoise=blend(.00099f,tun("GR_R",.00127f));
        const float shortNoise=blend(.00258f,tun("GR_B",.00295f));
        const float redCloud=tun("GR_HOT",.254f);
        // The integral of a separable, unit-variance random field
        // over a pixel has RMS equal to its 1-D aperture covariance.
        // Use the same basis as clouds(); 128 px/mm is the fitted scan.
        auto response=[&](float width,float radius,float mix){
            // Integrate both lobes and their cross-covariance. Their
            // convolution has variance width² + radius² in one axis.
            if(mix==0.f)return float(cloudCovariance(width*ppm,0)/cloudCovariance(width*128.f,0));
            double a=1.-mix,b=mix;
            double joint=std::hypot(double(width),double(radius))/std::sqrt(2.);
            auto variance=[&](double p){
                return a*a*cloudCovariance(width*p,0)/width
                    +2.*a*b*cloudCovariance(joint*p,0)/joint
                    +b*b*cloudCovariance(radius*p,0)/radius;
            };
            return float(variance(ppm)/variance(128.));
        };
        const float responseY=response(spread,radiusY,mixY)*(1.f-tun("GR_FALL",.09f)*coarse);
        const float responseR=response(corrC,radiusC,mixR);
        const float responseB=response(corrC,radiusC,mixB);
        const float yWidth=std::hypot(spread*ppm,apertureY);
        const float cWidth=std::hypot(corrC*ppm,aperture);
        const float cRadius=std::hypot(radiusC*ppm,aperture);
        const float chroma=1.f+1.50f*restore;
        const float coupled=tun("GR_COUPLE",.021f);
        const float chromaBandwidth=std::min(1.f,std::pow(ppm/128.f,tun("GR_BW",1.52f)));
        const float shadowGain=tun("GR_BODY",.40f)*resolved;
        const float toe=tun("GR_TOE",.0015f)*resolved*std::min(1.f,look.grain);
        // A second moment of the same random field captures extra fine
        // structure away from base + fog, without sharpening the scene.
        const float detail=tun("GR_ADJ",1.45f)*resolved;
        // Let the broad base dominate across the print toe. The extra
        // high frequencies enter over roughly one EV in linear green.
        const float adjacencyLo=tun("GR_ADJLO",.007f);
        const float adjacencyHi=tun("GR_ADJHI",.015f);
        const auto taps=scanKernel(yWidth,std::hypot(radiusY*ppm,apertureY),mixY);
        auto lag=[&](int d){
            float v=0;
            for(int i=d;i<int(taps.size());i++)v+=taps[i]*taps[i-d];
            return v;
        };
        const float lag1=lag(1);
        const float vMean=.25f*(1.f+lag(2)+2.f*lag1*lag1);
        scanClouds(a,w,h,salt+16,yWidth,std::hypot(radiusY*ppm,apertureY),mixY,tmp);
        scanClouds(b,w,h,salt+20,cWidth,cRadius,mixR,tmp);
        scanClouds(shared,w,h,salt+24,cWidth,cRadius,mixB,tmp);
        parallelFor(h,[&](int y){
            for(int x=0;x<w;x++){
                size_t i=size_t(y)*w+x;
                float* p=rgb.data()+3*i;
                float dark=(1.f-tRamp(p[1],.005f,.033f))*(1.f-tRamp(p[2],.025f,.10f));
                if(dark<=0)continue;
                float returned=participation.empty()?0.f:participation[i]/255.f;
                float red=tRamp(p[0],.025f,.18f)*(1.f-tRamp(p[0],.50f,.92f))*returned;
                float black=1.f-tRamp(p[0],.012f,.05f);
                float wgt=look.grain*dark;
                float f=wgt*(.38f+.62f*black);
                // Leave the deepest shadows at the measured noise floor.
                const float shoulderY=.70f*restore*tRamp(p[1],.002f,.008f)
                    +shadowGain*tRamp(p[1],.005f,.014f);
                float grainY=a[i];
                float k=detail*tRamp(p[1],adjacencyLo,adjacencyHi);
                if(k>0 && x && y && x+1<w && y+1<h){
                    float mean=.25f*(a[i-w]+a[i+w]+a[i-1]+a[i+1]);
                    float var=1.f+2.f*k*(1.f-lag1)+k*k*(1.f-2.f*lag1+vMean);
                    grainY=(grainY+k*(grainY-mean))/std::sqrt(var);
                }
                float yNoise=(gray*f*(1.f+shoulderY)+coupled*red*wgt)*grainY*responseY;
                // Chromatic detail has less bandwidth after a coarser scan.
                // Integrate the additional channel decorrelation over pixel area.
                float base=exposureFloor*dark*black*std::min(1.f,look.grain);
                p[0]+=yNoise+(longNoise*(1.f-.88f*coarse)*f*chroma+std::min(redCloud,.60f*std::max(p[0],0.f))*red*wgt)*b[i]*responseR+.86f*base;
                p[1]+=yNoise+base;
                p[2]+=yNoise+shortNoise*shared[i]*f*responseB*chromaBandwidth*chroma+1.35f*base;
                // The last part of the print toe tends to black continuously.
                // Its first derivative is one where it meets the linear branch.
                const float knee=toe*dark;
                if(knee>0.f){
                    for(int c=0;c<3;c++) if(p[c]<knee)p[c]=knee*knee/(2.f*knee-p[c]);
                }
            }
        });
    }
    scanAndWrite(rgb,w,h,look,st,out,ow,oh);
}
}
