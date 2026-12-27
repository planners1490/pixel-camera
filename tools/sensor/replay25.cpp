// Mac reference for app.grain.camera.Core.process, single input, no HDR, 1x.
// Same fixed-film white, optional IR guide, Wiener denoise and 8-bit P3 output.
#include "grain_core.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace gc;
static RawInfo metadata(int k,const int* head,const float* m,const float* shade){
    RawInfo i;
    i.w=head[0];i.h=head[1];i.cfa=head[2];i.shW=head[3];i.shH=head[4];
    i.shading=shade;i.white=m[0];
    std::copy_n(m+2,4,i.black);std::copy_n(m+6,4,i.noiseS);std::copy_n(m+10,4,i.noiseO);
    if(!fixedFilmColor(k==1,head[6],head[7],m+17,i.wb,i.ccm))i.w=0;
    return i;
}
extern "C" float small(const int* head,const float* m,const float* shade,const uint16_t* raw,uint8_t* dst){
    auto i=metadata(2,head,m,shade);
    if(!i.w)return 0;
    return previewRGB(raw,i.w,i,384,288,dst,1);
}
extern "C" int shot(int k,const int* head,const float* m,const float* shade,const uint16_t* raw,
                      float gain,const float* guide,uint8_t* dst,uint16_t* cfa){
    const bool mobile=k<4; k%=4;
    RawInfo i=metadata(k,head,m,shade);
    if(!i.w)return 0;
    int w=i.w,h=i.h;
    sanitizeNoise(raw,w,i);
    Look l;
    l.stock=k;l.ev100=m[1];l.rotation=head[5];l.seed=42;
    sceneWhite(l,i,m+14);
    if(mobile && !configureSensor(l,i,m+14))return 0;
    if(guide){l.nirExposure=gain;l.nirMap=guide;l.nirW=384;l.nirH=288;}
    float o=.25f*(i.noiseO[0]+i.noiseO[1]+i.noiseO[2]+i.noiseO[3]);
    l.noiseSd=2*std::sqrt(std::max(o,0.f)*(.0625f*i.wb[0]*i.wb[0]+.36f+.0225f*i.wb[3]*i.wb[3]));
    std::vector<float> mosaic((size_t)w*h);
    mergeBurst(&raw,&w,1,i,mosaic.data());
    if(cfa)toRaw16(mosaic.data(),i,cfa);
    recoverHighlights(mosaic.data(),nullptr,nullptr,nullptr,0,i);
    std::vector<float> im((size_t)w*h*3);
    sceneLinear(mosaic.data(),i,im.data());
    std::vector<float>().swap(mosaic);
    int ow,oh;
    developRGB(im,w,h,l,dst,&ow,&oh);
    return ow*oh==w*h;
}
