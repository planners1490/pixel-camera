// Host-only interface. Link with a single version of grain_core.cpp, never shipped.
#include "grain_core.cpp"
using namespace gc;
extern "C" {
void layer(int stock, const float* a, int n, float* out){
    for(int i=0;i<n;i++){
        float p[3]={a[i*3],a[i*3+1],a[i*3+2]};
        if(stock==3)krExpose(p);
        else if(stock==2){
            p[0]=face(p,dayFace,nullptr);
            p[1]=p[2]=p[0];
        }else printer(stock==1).expose(p);
        for(int k=0;k<3;k++)out[3*i+k]=p[k];
    }
}
void lutNir(const float* a,int n,float* out){
    for(int i=0;i<n;i++)out[i]=nirStops(a[i*3],a[i*3+1],a[i*3+2]);
}
float autoEV(float* src,int w,int h,int stock){
    std::vector<float> rgb(src,src+w*h*3);
    Look l;l.stock=stock;
    return meterGain(rgb,w,h,l,kStocks[stock]);
}
void render(int stock,float* src,int w,int h,float* opts,float* nir,int nw,int nh,float* linear){
    std::vector<float> rgb(src,src+w*h*3);
    std::vector<uint8_t> out(w*h*4);
    Look l;l.stock=stock;l.ev100=opts[0];l.ev=opts[1];l.grain=opts[2];l.halation=opts[3];
    l.seed=(uint32_t)opts[4];l.noiseSd=opts[5];l.nirMap=nir;l.nirW=nw;l.nirH=nh;
#if __has_include("infrared_guide.inc")
    l.nirExposure=opts[6];
#if __has_include("scene_light.inc")
    l.whiteU=opts[7];l.whiteV=opts[8];l.flicker=opts[9]>0;
#endif
#endif
    int ow,oh;
    developRGB(rgb,w,h,l,out.data(),&ow,&oh);
    std::copy(rgb.begin(),rgb.end(),linear);
}
}

// Evaluate the low-resolution inference stage with the same channel matrices
// as the device. For the original guide, the sampling grid equals the output
// grid here (equivalent to a 2x nearest-neighbour image sampled every 2 px).
extern "C" void infer(const float* scene,int w,int h,const float* net,float* result){
    size_t n=(size_t)w*h;
    std::vector<float> rgb(scene,scene+3*n);
#if __has_include("infrared_guide.inc")
    Look l;l.nirW=w;l.nirH=h;l.nirMap=net;
    IrGuide guide(rgb,w,h,l);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        size_t i=(size_t)y*w+x;
        auto sample=irSample(scene+3*i,1.f);
        result[i]=guide.stops(x,y,sample);
    }
#else
    std::vector<float> delta(n),tmp;
    for(size_t i=0;i<n;i++){
        auto* p=&rgb[3*i];
        float r=std::max(1.6605f*p[0]-.5876f*p[1]-.0728f*p[2],0.f);
        float g=std::max(-.1246f*p[0]+1.1329f*p[1]-.0083f*p[2],0.f);
        float b=std::max(-.0182f*p[0]-.1006f*p[1]+1.1187f*p[2],0.f);
        result[i]=nirStops(r,g,b);
        delta[i]=std::clamp(net[i],-4.f,4.f)-result[i];
    }
    gaussBlur(delta.data(),w,h,3.f,tmp);
    for(size_t i=0;i<n;i++)result[i]=std::clamp(result[i]+.8f*delta[i],-4.f,4.f);
#endif
}


// Common viewing transform for all three Gold measurements and predictions.
extern "C" void printGold(const float* src,int n,float* out){
    const auto& day=printer(false);
    parallelFor(n,[&](int i){
        float* p=&out[3*i];
        std::copy_n(src+3*i,3,p);
        day.neg(p);
        day.positive(p);
    });
}

extern "C" float referenceScale(int stock){
#if __has_include("infrared_guide.inc")
    if(stock==0 || stock==1)return printer(stock==1).reference;
#endif
    return 1;
}
#if __has_include("camera_color.inc")
extern "C" void optics(int stock,const float* src,int n,float* out){
    for(int i=0;i<n;i++){
        float* p=&out[3*i];
        std::copy_n(src+3*i,3,p);
        if(stock==3)scanner().transmit(p);
        else if(stock==2)paperViewer()(p);
        else printer(stock==1).neg(p);
    }
}
#endif
#if __has_include("scene_light.inc")
extern "C" void condition(int stock,const float* in,int n,float* out,const float* options,float* profile) {
    Look l;l.stock=stock;l.whiteU=options[1];l.whiteV=options[2];l.flicker=options[3]>0;
    SceneLight light(l,options[0]);
    profile[0]=light.blend;profile[1]=light.relativeRed;profile[2]=light.irScale;
    for(int i=0;i<n;i++){
        float* p=out+3*i;
        std::copy_n(in+3*i,3,p);
        if(stock==2) p[2]=p[1]=p[0]=light.red(p);
        else light.expose(p);
    }
}
#endif
#if __has_include("scene_light.inc")
// Uniform patch through the exact Cs41 and Endura curves. The input already
// contains metering, optical return, and layer interactions in stops.
extern "C" void printTungsten(const float* ev,int n,float* out){
    const auto& film=printer(true);
    for(int i=0;i<n;i++){
        auto* p=out+3*i;
        for(int c=0;c<3;c++)p[c]=film.amount(c,ev[3*i+c]);
        film.neg(p);
        film.positive(p);
    }
}
extern "C" void monoPrint(const float* change,int n,float* out){
    for(int i=0;i<n;i++)out[i]=silverPrint(change[i]);
}
#endif
#if __has_include("scene_light.inc")
// Spatial basis only. A neutral disk through the same gate as the app.
extern "C" void lampBasis(float* values,int w,int h,float ppm,float lobe,float sigma) {
    std::vector<float> x(values,values+w*h);
    Halation m;
    m.lobe=lobe;m.nearFraction=sigma>0?1.f:0.f;m.nearMm=std::max(0.f,sigma);
    const float all=1;
    returnLight(x,w,h,1,ppm,m,&all);
    std::copy(x.begin(),x.end(),values);
}
extern "C" void lampPrint(float* exp,int n,float* linear){
    const auto& film=printer(true);
    for(int i=0;i<n;i++){
        float* p=linear+3*i;
        std::copy_n(exp+3*i,3,p);
        logExposure(p,true);
        for(int c=0;c<3;c++)p[c]=film.amount(c,p[c]);
        film.neg(p);
        film.positive(p);
    }
}
#endif
