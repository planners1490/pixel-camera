// Scene illumination changes which spectra are plausible for a given
// sensor response. Keep the stock fixed. Do not white-balance the scene
// to its estimated illuminant. This is a frame-level mixture, not a
// per-pixel illuminant classifier or a measurement of infrared light.
struct Source {
    int family;
    float u,v,red,ir; // CIE 1976, HIE exposures relative to D65 per unit Y
};
#include "illuminants.inc"
static_assert(std::size(sources)==std::size(conditioned));

// Distance from the warm part of the Planckian locus in CIE 1976.
float thermalPlausibility(float u,float v){
    float best=1;
    for(size_t i=1;i<std::size(blackbodyUV);i++){
        const float* a=blackbodyUV[i-1];
        float dx=blackbodyUV[i][0]-a[0],dy=blackbodyUV[i][1]-a[1];
        float x=u-a[0],y=v-a[1];
        float t=std::clamp((x*dx+y*dy)/(dx*dx+dy*dy),0.f,1.f);
        x-=dx*t;y-=dy*t;
        best=std::min(best,x*x+y*y);
    }
    return std::exp(-best/(2*.0035f*.0035f));
}

#include "mobile.inc"

struct SceneLight {
    MobileResponse mobile;
    int stock;
    float irScale=1,relativeRed=1,blend=0;
    std::unique_ptr<float[][4]> response;

    SceneLight(const Look& l,float ev):mobile(l,ev),stock(l.stock) {
        const bool known=l.whiteU>.08f&&l.whiteU<.45f&&l.whiteV>.30f&&l.whiteV<.66f;
        float low=std::clamp((10.f-ev)*.25f,0.f,1.f);
        low=low*low*(3-2*low);
        // Old devices without a neutral estimate use a conservative low-light
        // correction. A reported 50/60 Hz component is additional evidence.
        const float artificial=l.flicker?1.f:low;
        if(artificial<=0)return;
        constexpr float dim[]={.05f,.32f,.30f,.23f,.10f};
        constexpr float mains[]={.025f,.10f,.31f,.46f,.105f};
        constexpr int count[]={3,3,5,5,3};
        constexpr size_t n=std::size(sources);
        const auto& prior=l.flicker?mains:dim;
        float weight[n],distance[n],closest=1;
        for(size_t i=0;i<n;i++){
            float du=l.whiteU-sources[i].u,dv=l.whiteV-sources[i].v;
            distance[i]=known?du*du+dv*dv:0;
            closest=std::min(closest,distance[i]);
        }
        float sum=0,heat=0;
        for(size_t i=0;i<n;i++){
            int f=sources[i].family;
            weight[i]=prior[f]/count[f]*std::exp((closest-distance[i])/(2*.008f*.008f));
            sum+=weight[i];
            if(f==1)heat+=weight[i];
        }
        // A thermal source is well represented by the broad-spectrum
        // model. Shrink the correction near those whites, and outside
        // the support of the available CIE illuminants.
        float confidence=known?std::exp(-closest/(2*.032f*.032f)):(l.flicker?.66f:.34f);
        const float thermal=known?thermalPlausibility(l.whiteU,l.whiteV):0;
        float confidenceHeat=(1-(l.flicker?.25f:.65f)*heat/sum)*(1-(l.flicker?.50f:.72f)*thermal);
        blend=(l.flicker?.92f:.82f)*artificial*confidence*confidenceHeat;
        if(blend<.001f)return;
        float red=0,ir=0;
        for(size_t i=0;i<n;i++) {
            weight[i]/=sum;
            red+=weight[i]*sources[i].red;
            ir+=weight[i]*sources[i].ir;
        }
        // NIR ambiguity is large even at similar white points. Limit the
        // leverage of a high thermal estimate under a non-thermal source.
        float trust=artificial*confidence;
        irScale=std::exp(trust*std::log(std::clamp(ir,.035f,4.f)));
        relativeRed=1+trust*(red-1);

        // Sum once per frame. A pixel still needs only one lookup. The
        // response is in linear layer exposure. sqrt encoding is for storage.
        const int offset=stock==1?7:stock==3?4:stock==2?3:0;
        const int channels=stock==2?1:3;
        response=std::make_unique<float[][4]>(3267);
        for(size_t k=0;k<n;k++){
            float s=weight[k]*blend/(16000.f*16000.f);
            for(int i=0;i<3267;i++)for(int c=0;c<channels;c++){
                float q=conditioned[k][i][offset+c];
                response[i][stock==2?3:c]+=s*q*q;
            }
        }
        for(int i=0;i<3267;i++)for(int c=0;c<channels;c++){
            const float base=stock==1?lampFace[i][c]:stock==3?exposureFaces[i][c]:dayFace[i][stock==2?3:c];
            response[i][stock==2?3:c]+=(1-blend)*base;
        }
    }
    void generic(float* p)const{
        if(response)face(p,response.get(),p);
        else if(stock==1)face(p,lampFace,p);
        else if(stock==3)face(p,exposureFaces,p);
        else face(p,dayFace,p);
    }
    void expose(float* p)const{
        if(!mobile.table){generic(p);return;}
        float extra[3];
        float w=mobile.sample(p,extra);
        generic(p);
        for(int c=0;c<3;c++)p[c]=p[c]*(1-w)+extra[c];
    }
    float red(const float* p)const{
        float previous=face(p,response?response.get():dayFace,nullptr);
        if(!mobile.table)return previous;
        float extra[3];
        float w=mobile.sample(p,extra);
        return previous*(1-w)+extra[0];
    }
};
