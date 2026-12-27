#include <jni.h>
#include <new>
#include <stdexcept>
#include <cmath>
#include <vector>
#include "grain_core.h"

namespace {
struct Floats {
    JNIEnv* env; jfloatArray arr; float* p;
    Floats(JNIEnv* e, jfloatArray a) : env(e), arr(a), p(a ? e->GetFloatArrayElements(a, nullptr) : nullptr) {}
    ~Floats() { if (p) env->ReleaseFloatArrayElements(arr, p, JNI_ABORT); }
};
}

// frames: direct ByteBuffers of RAW_SENSOR uint16; strides in pixels.
// noise: S[4] then O[4]; look: ev, warmth, tint, grain, halation[, stock[, ev100]].
extern "C" JNIEXPORT void JNICALL
Java_app_grain_camera_Core_process(JNIEnv* env, jclass, jobjectArray frames, jintArray strides, jint w, jint h, jint cfa,
                                   jfloatArray black, jfloat white, jfloatArray noise, jfloatArray wb, jfloatArray ccm,
                                   jfloatArray shading, jint shW, jint shH, jfloatArray look, jint rotation, jint seed, jint zoom,
                                   jobject outRgba, jobject outRaw,
                                   jobjectArray shorts, jintArray shortStrides, jfloatArray shortRatios,
                                   jfloatArray nirMap, jint nirW, jint nirH) {
    int n = env->GetArrayLength(frames);
    std::vector<const uint16_t*> ptrs(n);
    for (int i = 0; i < n; i++) {
        jobject b = env->GetObjectArrayElement(frames, i);
        ptrs[i] = static_cast<const uint16_t*>(env->GetDirectBufferAddress(b));
        env->DeleteLocalRef(b);
    }
    std::vector<int> st(n);
    env->GetIntArrayRegion(strides, 0, n, st.data());
    Floats bl(env, black), no(env, noise), g(env, wb), c(env, ccm), sh(env, shading), lk(env, look), sr(env, shortRatios);
    int ns = shorts ? env->GetArrayLength(shorts) : 0;
    std::vector<const uint16_t*> sp(ns);
    for (int i = 0; i < ns; i++) {
        jobject b = env->GetObjectArrayElement(shorts, i);
        sp[i] = static_cast<const uint16_t*>(env->GetDirectBufferAddress(b));
        env->DeleteLocalRef(b);
    }
    std::vector<int> sst(ns);
    if (ns) env->GetIntArrayRegion(shortStrides, 0, ns, sst.data());

    gc::RawInfo info;
    info.w = w; info.h = h; info.cfa = cfa; info.white = white;
    for (int i = 0; i < 4; i++) {
        info.black[i] = bl.p[i]; info.noiseS[i] = no.p[i]; info.noiseO[i] = no.p[4 + i]; info.wb[i] = g.p[i];
    }
    for (int i = 0; i < 9; i++) info.ccm[i] = c.p[i];
    info.shading = sh.p; info.shW = shW; info.shH = shH;

    gc::sanitizeNoise(ptrs[0], st[0], info);

    gc::Look L;
    L.ev = lk.p[0]; L.warmth = lk.p[1]; L.tint = lk.p[2]; L.grain = lk.p[3]; L.halation = lk.p[4];
    if (env->GetArrayLength(look) > 5) L.stock = (int)lk.p[5];
    if (env->GetArrayLength(look) > 6) L.ev100 = lk.p[6];
    if (env->GetArrayLength(look)>7 && lk.p[7]>0) L.nirExposure=lk.p[7];
    if (env->GetArrayLength(look)>=12) {
        gc::sceneWhite(L,info,lk.p+8);
        L.flicker=lk.p[11]>0;
    }
    if(env->GetArrayLength(look)>=13 && lk.p[12]>.5f)
        gc::configureSensor(L,info,lk.p+8);
    L.rotation = rotation; L.seed = (uint32_t)seed;
    Floats nm(env, nirMap);
    if (nm.p && nirW > 1 && nirH > 1 && env->GetArrayLength(nirMap) >= nirW * nirH) { L.nirMap = nm.p; L.nirW = nirW; L.nirH = nirH; }
    {   // read noise of the merged burst as luminance in scene-linear units, with a 2x margin (see Look.noiseSd)
        float o = 0.25f * (info.noiseO[0] + info.noiseO[1] + info.noiseO[2] + info.noiseO[3]);
        float wr = info.wb[0], wbb = info.wb[3];
        L.noiseSd = 2 * std::sqrt(std::max(o, 0.f) / std::max(n, 1) * (0.0625f * wr * wr + 0.36f + 0.0225f * wbb * wbb));
    }

    // C++ exceptions must not cross JNI (that aborts the process); surface them as Java errors instead.
    try {
        std::vector<float> merged((size_t)w * h);
        gc::mergeBurst(ptrs.data(), st.data(), n, info, merged.data());
        if (outRaw) gc::toRaw16(merged.data(), info, static_cast<uint16_t*>(env->GetDirectBufferAddress(outRaw)));
        std::vector<uint8_t> clipped;
        L.haloPeaks=gc::usePeakRecovery(L,sr.p,ns);
        gc::recoverHighlights(merged.data(), sp.data(), sst.data(), sr.p, ns, info,
                              L.stock==1 && L.halation>0 ? &clipped : nullptr, L.haloPeaks);
        if(!clipped.empty())L.haloShort=clipped.data();
        int ow, oh;
        auto* rgba = static_cast<uint8_t*>(env->GetDirectBufferAddress(outRgba));
        std::vector<float> rgb((size_t)w*h*3);
        if (zoom==2) gc::superRes2x(ptrs.data(),st.data(),n,info,merged.data(),rgb.data());
        else gc::sceneLinear(merged.data(),info,rgb.data());
        if(L.stock==1 && L.halation>0){
            L.haloBayer=merged.data(); L.haloWhite=info.hdrMax; L.haloZoom=zoom;
        } else std::vector<float>().swap(merged);
        gc::developRGB(rgb,w,h,L,rgba,&ow,&oh);
    } catch (const std::bad_alloc&) {
        env->ThrowNew(env->FindClass("java/lang/OutOfMemoryError"), "native develop: out of memory");
    } catch (const std::exception& e) {
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
    }
}

// One raw frame -> small sRGB image (ow*oh*3 bytes into the direct buffer `out`) for the infrared estimator.
extern "C" JNIEXPORT jfloat JNICALL
Java_app_grain_camera_Core_preview(JNIEnv* env, jclass, jobject frame, jint stride, jint w, jint h, jint cfa, jfloatArray black, jfloat white,
                                   jfloatArray wb, jfloatArray ccm, jint ow, jint oh, jobject out, jint zoom,
                                   jfloatArray shading, jint shW, jint shH) {
    Floats bl(env, black), g(env, wb), c(env, ccm),sh(env,shading);
    gc::RawInfo info;
    info.w = w; info.h = h; info.cfa = cfa; info.white = white;
    for (int i = 0; i < 4; i++) { info.black[i] = bl.p[i]; info.wb[i] = g.p[i]; }
    for (int i = 0; i < 9; i++) info.ccm[i] = c.p[i];
    info.shading=sh.p;info.shW=shW;info.shH=shH;
    try {
        return gc::previewRGB(static_cast<const uint16_t*>(env->GetDirectBufferAddress(frame)), stride, info, ow, oh,
                       static_cast<uint8_t*>(env->GetDirectBufferAddress(out)),zoom);
    } catch (const std::exception& e) {
        env->ThrowNew(env->FindClass("java/lang/RuntimeException"), e.what());
        return 1.f;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_app_grain_camera_Core_filmPreview(JNIEnv* env,jclass,jobject dst,jint stock) {
    if(env->GetDirectBufferCapacity(dst)>=33*33*33*4)
        gc::filmPreview(static_cast<uint8_t*>(env->GetDirectBufferAddress(dst)),stock);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_app_grain_camera_Core_filmColor(JNIEnv* env,jclass,jboolean tungsten,jint first,jint second,
                                     jfloatArray matrices,jfloatArray wb,jfloatArray ccm) {
    if(env->GetArrayLength(matrices)!=36||env->GetArrayLength(wb)!=4||env->GetArrayLength(ccm)!=9)
        return JNI_FALSE;
    float m[36],g[4],c[9];
    env->GetFloatArrayRegion(matrices,0,36,m);
    env->GetFloatArrayRegion(wb,0,4,g);
    if(!gc::fixedFilmColor(tungsten,first,second,m,g,c))return JNI_FALSE;
    env->SetFloatArrayRegion(wb,0,4,g);
    env->SetFloatArrayRegion(ccm,0,9,c);
    return JNI_TRUE;
}
