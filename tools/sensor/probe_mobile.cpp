#include "grain_core.cpp"
using namespace gc;
// Host interface for comparing camera response on externally measured materials.
extern "C" int mobile_film(const float* rgb, int count, int stock, const float* meta, float* output, float* state) {
    RawInfo in;
    std::copy_n(meta,4,in.wb);
    std::copy_n(meta+4,9,in.ccm);
    Look l;l.stock=stock;l.flicker=meta[17]>.5f;
    sceneWhite(l,in,meta+13);
    if(meta[18]>.5f && !configureSensor(l,in,meta+13))return -1;
    const SceneLight scene(l,meta[16]);
    state[0]=scene.mobile.amount;
    state[1]=scene.mobile.sourceTrust;
    state[2]=scene.blend;
    state[3]=scene.irScale;
    for(int j=0;j<count;j++) {
        const float* p=rgb+3*j;
        float* q=output+4*j;
        float extra[3]{};
        q[3]=scene.mobile.table?scene.mobile.sample(p,extra):0;
        if(stock==2)q[2]=q[1]=q[0]=scene.red(p);
        else{std::copy_n(p,3,q);scene.expose(q);}
    }
    return int(l.sensorProfile);
}
