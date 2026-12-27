// Single captured CFA -> production demosaicer, and matching input to NIR.
// Metadata interpreted by raw_capture.py. No access to the Android camera HAL.
#include "grain_core.h"
#include <algorithm>
extern "C" float demosaic(const uint16_t* mosaic,int w,int h,int cfa,const float* metadata,
                         const float* shading,int sw,int sh,float* scene,uint8_t* guide) {
    gc::RawInfo info;
    info.w=w;info.h=h;info.cfa=cfa;
    info.shading=shading;info.shW=sw;info.shH=sh;
    info.white=metadata[0];
    std::copy_n(metadata+1,4,info.black);
    std::copy_n(metadata+5,4,info.wb);
    std::copy_n(metadata+9,9,info.ccm);
    std::copy_n(metadata+18,4,info.noiseS);
    std::copy_n(metadata+22,4,info.noiseO);
    std::vector<float> bayer((size_t)w*h);
    gc::normalize(mosaic,w,info,bayer.data());
    gc::sceneLinear(bayer.data(),info,scene);
    return gc::previewRGB(mosaic,w,info,384,288,guide);
}
extern "C" int calibration(int tungsten,int first,int second,const float* matrices,float* wb,float* ccm) {
    return gc::fixedFilmColor(tungsten,first,second,matrices,wb,ccm);
}
extern "C" void scene_white(int tungsten,const float* wb,const float* ccm,const float* neutral,float* uv){
    gc::RawInfo info;gc::Look look;
    look.stock=tungsten?1:0;
    std::copy_n(wb,4,info.wb);
    std::copy_n(ccm,9,info.ccm);
    gc::sceneWhite(look,info,neutral);
    uv[0]=look.whiteU;uv[1]=look.whiteV;
}
