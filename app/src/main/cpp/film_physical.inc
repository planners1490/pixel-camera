// Included inside namespace gc. Image long edge corresponds to a 36 mm gate.
namespace {

// --- radix-2 FFT for the large halation convolution -------------------------------------------------------
void fftPow2(cf* a, int n, int stride, const cf* tw, bool inv) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[(size_t)i * stride], a[(size_t)j * stride]);
    }
    for (int len = 2; len <= n; len <<= 1) {
        int step = n / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < len / 2; k++) {
                cf w = tw[k * step];
                if (inv) w = std::conj(w);
                cf& x = a[(size_t)(i + k) * stride];
                cf& y = a[(size_t)(i + k + len / 2) * stride];
                cf t = y * w;
                y = x - t; x += t;
            }
    }
}

struct Grid2 {
    int W, H;
    std::vector<cf> d, twW, twH;
    Grid2(int W_, int H_) : W(W_), H(H_), d((size_t)W_ * H_) {
        twW.resize(W / 2); twH.resize(H / 2);
        for (int k = 0; k < W / 2; k++) twW[k] = std::polar(1.f, -2 * (float)M_PI * k / W);
        for (int k = 0; k < H / 2; k++) twH[k] = std::polar(1.f, -2 * (float)M_PI * k / H);
    }
    void fft(bool inv) {
        parallelFor(H, [&](int y) { fftPow2(&d[(size_t)y * W], W, 1, twW.data(), inv); });
        parallelFor(W, [&](int x) { fftPow2(&d[x], H, W, twH.data(), inv); });
        if (inv) { float s = 1.f / ((float)W * H); for (auto& v : d) v *= s; }
    }
};
int pow2ceil(int v) { int p = 1; while (p < v) p <<= 1; return p; }

#include "return_light.inc"

#include "shadow_detail.inc"

} // namespace

#include "negative.inc"

// KODAK High-Speed Infrared (HIE), black and white, through a No. 25 red filter.
//
// Visible-red exposure is a weighted spectral estimate. The long-pass
// component is inferred from a registered RGB/NIR training set. F-13 and
// Wratten 2 #25 give ~69% beyond 700 nm on a neutral reflector under D65.
// D-76 curve and RMS 18 from F-13. The returned fraction is an effective
// parameter fit jointly with the direct transfer, not a measured albedo.
namespace {
#include "nir_lut.inc"

#ifndef IR_NIRSHARE
#define IR_NIRSHARE irShare[0][0]
#endif
#ifndef IR_HAL
#define IR_HAL irReturn[0][0]
#endif
#ifndef IR_BASE
#define IR_BASE 0.1016f   // 4-mil ESTAR base, 135-36 HIE
#endif
#ifndef IR_GRAIN
#define IR_GRAIN 1.0f
#endif
#ifndef IR_GRAINMM
#define IR_GRAINMM 0.014f
#endif
#ifndef IR_EXP
#define IR_EXP 1.f        // meter through the filter, neutral HIE reference at log H -0.85
#endif
#ifndef IR_NIRGAIN
#define IR_NIRGAIN 1.f    // strength of the learned infrared departure from visible luminance (stops x this)
#endif

inline Halation hieSupport() {
    Halation m;
    m.baseMm = tun("IR_BASE", IR_BASE);
    m.lobe = irReturn[0][1];
    m.plate = irReturn[0][2];
    m.albedo = 0;
    return m;
}
inline float nirStops(float r, float g, float b) { // linear sRGB -> log2(NIR / luminance)
    float s = r + g + b;
    if (s < 1e-6f) return 0;
    float fa = std::clamp(((r - g) / s - kNirA0) / (kNirA1 - kNirA0) * kNirNA - 0.5f, 0.f, kNirNA - 1.001f);
    float fb = std::clamp(((b - 0.5f * (r + g)) / s - kNirB0) / (kNirB1 - kNirB0) * kNirNB - 0.5f, 0.f, kNirNB - 1.001f);
    int ia = (int)fa, ib = (int)fb;
    float ta = fa - ia, tb = fb - ib;
    float y = 0.2126f * r + 0.7152f * g + 0.0722f * b;
    // luminance layers at 0.03, 0.12, 0.5 (log spacing)
    float fl = std::clamp(y <= 0.12f ? (std::log2(std::max(y, 1e-5f) / 0.03f) / 2.f) : 1 + std::log2(y / 0.12f) / 2.06f, 0.f, 1.999f);
    int il = (int)fl;
    float tl = fl - il;
    auto at = [&](int l) {
        const float* t = kNirLut + (size_t)l * kNirNA * kNirNB;
        return (t[ib * kNirNA + ia] * (1 - ta) + t[ib * kNirNA + ia + 1] * ta) * (1 - tb) +
               (t[(ib + 1) * kNirNA + ia] * (1 - ta) + t[(ib + 1) * kNirNA + ia + 1] * ta) * tb;
    };
    return at(il) * (1 - tl) + at(il + 1) * tl;
}
#include "infrared_guide.inc"
// EPFL's long-pass image is not spectrally identical to the 700–935 nm
// part of F-13. The shorter-wave overlap below its cutoff is approximated
// from visible red. Fit on 559 USGS material spectra, see usgs.py.
inline float hieInfrared(float red,float longPass){
    return longPass+.14f*(red-longPass);
}
inline float hieD(float stops) {
    return sampleCurve(irD,0,64+8*stops);
}
// Uniform diffusion enlarger, relative exposure H = H18 * T / T18.
// Neutral silver paper approximation. Reflectance includes paper white and
// black. No digital expansion of the support to artificial black or white.
inline float silverPrint(float deltaD){
    float density=sampleCurve(silverPaper,0,128.f*(silverTiming[0][0]-deltaD));
    return std::pow(10.f,-density);
}
} // namespace

void developInfrared(std::vector<float>& rgb, int w, int h, const Look& look, const Stock& st, float gain, float sceneEV,
                     uint8_t* out, int* outW, int* outH) {
    const size_t N = (size_t)w * h;
    const float pxPerMm = std::max(w, h) / 36.f;
    std::vector<float> tmp;
    const float t_NIR = tun("IR_NIRSHARE", IR_NIRSHARE), t_HAL = tun("IR_HAL", IR_HAL);
    const float t_GRAINPOW = tun("IR_GRAINPOW", 0.9f);
    const float t_GRAIN = tun("IR_GRAIN", IR_GRAIN), t_GRAINMM = tun("IR_GRAINMM", IR_GRAINMM), t_NIRGAIN = tun("IR_NIRGAIN", IR_NIRGAIN);

    cleanShadows(rgb, w, h, pxPerMm, 4.f, 0.2f, 16.f, 12.f, tmp, look.noiseSd);

    const SceneLight light(look,sceneEV);
    // Keep a low-light prior for unprofiled phones. Where metadata are
    // available, use the estimated red and IR energy per unit luminance.
    const float ledW=tun("PH_LEDW",std::clamp((9.f-sceneEV)/3.f,0.f,1.f));
    float irScale=1-.85f*ledW;
    if (light.response) {
        float trust=look.whiteU>0||look.flicker?1.f:.25f;
        irScale+=trust*(light.irScale-irScale);
    }
    const float wN=t_NIR*irScale, wR=1-t_NIR, wSum=wN+wR;
    std::vector<float> E(N);
    {
        IrGuide guide(rgb,w,h,look);
        parallelFor(h,[&](int y){
            for(int x=0;x<w;x++){
                const float* p=&rgb[((size_t)y*w+x)*3];
                auto sample=irSample(p,look.nirExposure);
                float nir=sample.Y*std::exp2(t_NIRGAIN*guide.stops(x,y,sample));
                float red=light.red(p);
                E[(size_t)y*w+x]=(wR*red+wN*hieInfrared(red/light.relativeRed,nir))/wSum;
            }
        });
    }
    // meter what the film sees: a frame full of foliage is several stops brighter in the infrared, and the
    // photographer's filter factor took that into account
    parallelFor(h, [&](int y) {
        for (int x = 0; x < w; x++) { size_t i = (size_t)y * w + x; rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = E[i]; }
    });
    gain = meterGain(rgb, w, h, look, st) * tun("IR_EXP", IR_EXP);
    for (auto& v : E) v *= gain;
    std::vector<float>().swap(rgb);

    // Fit F-13 to the direct image plus a broad returned-light component.
    {
        std::vector<float> e2, H;
        if (look.halation > 0 && t_HAL > 0) {
            H=E;
            const float all=1;
            returnLight(H,w,h,1,pxPerMm,hieSupport(),&all);
        }
        stockMtf(E,e2,tmp,w,h,pxPerMm,3);
        const float hf = H.empty() ? 0 : std::min(t_HAL * look.halation, 0.6f);
        parallelFor(h, [&](int y) {
            for (int x = 0; x < w; x++) {
                size_t i = (size_t)y * w + x;
                E[i] = (1 - hf) * std::max(E[i],0.f) + (hf > 0 ? hf * H[i] : 0.f);
            }
        });
    }

    // negative: density from the sheet's curve; grain: RMS 18 at density 1.0 (48 um aperture), growing with
    // density (fitted to reference scans: thin shadows are much cleaner than the mid-tones), scaled to the pixel area
    // and clumped
    std::vector<float> g(N);
    const float gs=t_GRAINMM*pxPerMm;
    if(look.grain>0) clouds(g,w,h,look.seed*16+2000,gs,tmp);
    const float apScale=apertureGain(pxPerMm,gs)*t_GRAIN*look.grain;
    const float dFog = irD[0][0];
    parallelFor(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            float d = hieD(std::log2(std::max(E[i], 1e-7f) / 0.18f)) - dFog;
            d += apScale * 0.018f * std::pow(std::clamp(d / (1.f-dFog), 0.04f, 1.8f), t_GRAINPOW) * g[i];
            E[i] = std::pow(10.f, -d); // transmittance, for the scanner's optics
        }
    });
    std::vector<float>().swap(g);
    opticalBlur(E.data(), w, h, 0.7f * pxPerMm / 111.f, tmp);

    // Expose MULTIGRADE RC DELUXE #1 with the blurred transmittance.
    const float referenceD=hieD(0)-dFog;
    rgb.resize(N * 3);
    parallelFor(h, [&](int y) {
        for (int x = 0; x < w; x++) {
            size_t i = (size_t)y * w + x;
            float d = -std::log10(std::max(E[i], 1e-6f));
            float L=silverPrint(d-referenceD);
            rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = L;
        }
    });
    scanAndWrite(rgb, w, h, look, st, out, outW, outH);
}

// ---------------------------------------------------------------------------------------------------------------
// KODAK Kodachrome 64 (KR), K-14 colour reversal (slide) film.
//
// E-88 June 2009, p.4. The three measured density curves are relative to
// the chosen green midtone. The long-exposure end reaches clear base.
namespace {
// Full vector traces, log10 H from -2.400 to +0.400 in 0.002 steps.
constexpr float kKrCurveD[][3]={
#include "kr_curve.inc"
};
constexpr int kKrCurveN=sizeof(kKrCurveD)/sizeof(kKrCurveD[0]);
static_assert(kKrCurveN==1401);
constexpr auto& kKrMidD=kKrCurveD[862]; // retained -0.676 log H reference
constexpr auto& kKrDmin=kKrCurveD[kKrCurveN-1];
constexpr auto& kMaxD=kKrCurveD[0];
inline void krExpose(float* p) {face(p,exposureFaces,p);}

// No extrapolated tail. The trace covers 9.3 stops including the dark end.
inline float krCurveD(int c,float le) {
    return sampleCurve(kKrCurveD,c,862.f+500.f*le);
}

// Neutral sensitometric strip inverted with ISO Status A responses in kr.py.
// For chromatic exposures assume separable development of the three layers.
inline float krDye(int c,float d){
    static constexpr float amounts[][3]={
#include "kr_amount.inc"
    };
    float t=std::clamp(d*512.f,0.f,2048.f);
    int i=std::min(2047,int(t));
    return amounts[i][c]+(t-i)*(amounts[i+1][c]-amounts[i][c]);
}

// K-14 transparency under D50 viewing illumination (E-88, p.1).
// Capture illuminant and the 3200 K visual-density standard are separate.
static constexpr float kKrBands[][6]={
#include "kr_bands.inc"
};
static constexpr float kKrToP3[][3]={
#include "kr_to_p3.inc"
};
struct SlideScanner {
    Transmission transmit;
    float clear[3],gamma[3];
    SlideScanner():transmit(kKrBands,.1f,kKrToP3){
        float mid[3];
        for(int c=0;c<3;c++){
            clear[c]=krDye(c,kKrDmin[c]);
            mid[c]=krDye(c,kKrMidD[c]);
        }
        transmit(clear);
        transmit(mid);
        for(int c=0;c<3;c++) gamma[c]=std::log(.18f/.95f)/std::log(mid[c]/clear[c]);
    }
    void scan(float* p) const {
        transmit(p);
        for(int c=0;c<3;c++) p[c]=.95f*std::pow(std::max(p[c]/clear[c],0.f),gamma[c]);
    }
};
const SlideScanner& scanner(){static const SlideScanner instance; return instance;}

// Sampling a subpixel Gaussian directly aliases high frequencies back into the
// passband. Integrate its transfer function over the available Nyquist band.
void krDiffuse(float* d,int w,int h,float sigma,std::vector<float>& tmp){
    if(sigma>=1.15f){gaussBlur(d,w,h,sigma,tmp);return;}
    constexpr int r=7, n=128;
    std::vector<float> taps(2*r+1);
    float sum=0;
    for(int i=1;i<=r;i++){
        double v=0;
        for(int j=0;j<n;j++){
            double f=M_PI*(j+.5)/n;
            v+=std::exp(-.5*f*f*sigma*sigma)*std::cos(i*f);
        }
        taps[r+i]=taps[r-i]=float(v/n);
        sum+=2*taps[r+i];
    }
    taps[r]=1-sum;
    separable(d,w,h,taps,tmp);
}

// Kodak E-88 F002_0489AC. Fit three effective diffusion lengths and
// two development adjacency scales. Gaussian variances add, so accumulate
// the five physical radii in order using one intermediate image.
void krMtf(std::vector<float>& a,std::vector<float>& b,std::vector<float>& tmp,
           int w,int h,float ppm){
    static constexpr float model[][9]={
#include "kr_transfer.inc"
    };
    const float* p=model[0];
    const float weight[]={p[3],(1-p[3])*p[4],(1-p[3])*(1-p[4])};
    float last=0;
    b=a;
    auto spread=[&](float um) {
        const float sigma=.001f*ppm*std::sqrt(um*um-last*last);
        krDiffuse(b.data(),w,h,sigma,tmp);
        last=um;
    };
    for(int k=0;k<3;k++) {
        spread(p[k]);
        for(size_t i=0;i<a.size();i++) a[i]=(k==0?0.f:a[i])+weight[k]*b[i];
    }
    auto adjacency=[&](float distance,float gain) {
        spread(distance);
        for(size_t i=0;i<a.size();i++) {
            float diff=a[i]-b[i];
            // Strong steps receive less edge enhancement than the small
            // sinusoidal chart contrast. Preserve the weak-signal slope.
            a[i]+=gain*diff/std::sqrt(1+25*diff*diff);
        }
    };
    adjacency(p[6],p[5]/(1+p[7]));
    adjacency(p[8],p[7]);
}
} // namespace

void developKodachrome(std::vector<float>& rgb,int w,int h,const Look& look,
                       const Stock& st,float gain,float sceneEV,uint8_t* out,int* outW,int* outH){
    const size_t N=(size_t)w*h;
    const float ppm=std::max(w,h)/36.f;
    std::vector<float> tmp;
    const SceneLight light(look,sceneEV);
    cleanShadows(rgb,w,h,ppm,1.4f,0.18f,12.f,8.f,tmp,look.noiseSd);
    float filter[]={std::exp2(.08f*look.warmth),std::exp2(-.08f*look.tint),std::exp2(-.08f*look.warmth)};
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++){
            float* p=&rgb[((size_t)y*w+x)*3];
            for(int c=0;c<3;c++) p[c]*=gain*filter[c];
            light.expose(p);
            for(int c=0;c<3;c++) p[c]=krCurveD(c,std::log10(std::max(1e-9f,p[c])/0.18f));
        }
    });
    std::vector<float> a(N),b(N),shared(N);
    float gs=0.007f*ppm;
    // E-88's 0.010 is a visual RMS. Convert it through the Jacobian of
    // the overlapping dye spectra at Dvis=1 before injecting layer noise.
    static constexpr float layerSigma[][1]={
#include "kr_granularity.inc"
    };
    float amp=look.grain*layerSigma[0][0]*apertureGain(ppm,gs);
    if(amp>0) clouds(shared,w,h,look.seed*16+3000,gs,tmp);
    for(int c=0;c<3;c++){
        for(size_t i=0;i<N;i++) a[i]=rgb[3*i+c];
        krMtf(a,b,tmp,w,h,ppm);
        if(amp>0) clouds(b,w,h,look.seed*16+3004+4*c,gs,tmp);
        parallelFor(h,[&](int y){
            for(int x=0;x<w;x++){
                size_t i=(size_t)y*w+x;
                float d=a[i];
                // Density dependence and cross-layer correlation are estimates.
                float envelope=std::clamp((d-kKrDmin[c])/(1-kKrDmin[c]),0.f,1.f)
                              *std::clamp((kMaxD[c]-d)/(kMaxD[c]-1.4f),0.f,1.f);
                float noise=amp*std::sqrt(envelope)*(0.96f*shared[i]+0.28f*b[i]);
                rgb[3*i+c]=krDye(c,std::clamp(d+noise,kKrDmin[c],kMaxD[c]));
            }
        });
    }
    const auto& device=scanner();
    parallelFor(h,[&](int y){
        for(int x=0;x<w;x++) device.transmit(&rgb[((size_t)y*w+x)*3]);
    });
    // Fixed scanner optics after transmission, before encoding.
    for(int c=0;c<3;c++){
        for(size_t i=0;i<N;i++) a[i]=rgb[3*i+c];
        opticalBlur(a.data(),w,h,0.003f*ppm,tmp);
        for(size_t i=0;i<N;i++) rgb[3*i+c]=.95f*std::pow(std::max(a[i]/device.clear[c],0.f),device.gamma[c]);
    }
    scanAndWrite(rgb,w,h,look,st,out,outW,outH);
}

// Packed 33^3 log-exposure cube for GLES2, generated by the capture model.
// Input is Rec.2020 before emulsion exposure, output is encoded sRGB.
void filmPreview(uint8_t* dst,int stock){
    float axis[33];
    for(int i=0;i<=32;i++) axis[i]=.18f*std::exp2(-8.f+i*.375f);
    for(int z=0;z<=32;z++) for(int y=0;y<=32;y++) for(int x=0;x<=32;x++){
        float p[]={axis[x],axis[y],axis[z]};
        if(stock==3){
            krExpose(p);
            for(int c=0;c<3;c++) p[c]=krDye(c,krCurveD(c,std::log10(std::max(p[c],1e-9f)/.18f)));
            scanner().scan(p);
        }else if(stock==2){
            float r=std::max(0.f,1.6605f*p[0]-.5876f*p[1]-.0728f*p[2]);
            float g=std::max(0.f,-.1246f*p[0]+1.1329f*p[1]-.0083f*p[2]);
            float b=std::max(0.f,-.0182f*p[0]-.1006f*p[1]+1.1187f*p[2]);
            float nir=(.2126f*r+.7152f*g+.0722f*b)*std::exp2(IR_NIRGAIN*nirStops(r,g,b));
            float red=face(p,dayFace,nullptr);
            float e=IR_EXP*((1-IR_NIRSHARE)*red+IR_NIRSHARE*hieInfrared(red,nir));
            float d=hieD(std::log2(std::max(e,1e-9f)/.18f))-hieD(0);
            p[0]=p[1]=p[2]=silverPrint(d);
        }else{
            auto& film=printer(stock==1);
            for(float& v:p)v*=film.reference;
            film.expose(p);
            logExposure(p,film.tungsten);
            for(int c=0;c<3;c++) p[c]=film.amount(c,p[c]);
            film.neg(p);
            film.positive(p);
        }
        float rgb[]={1.22494f*p[0]-.22494f*p[1],1.042057f*p[1]-.042057f*p[0],
                     1.09828f*p[2]-.01964f*p[0]-.07864f*p[1]};
        auto* q=dst+4*((y*33+z)*33+x);
        for(int c=0;c<3;c++) q[c]=uint8_t(255*srgbOetf(std::clamp(rgb[c],0.f,1.f))+.5f);
        q[3]=255;
    }
}

void slidePreview(uint8_t* dst){filmPreview(dst,3);}
