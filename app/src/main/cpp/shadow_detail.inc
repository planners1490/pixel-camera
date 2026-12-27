// Suppress sensor noise before film exposure. Keep the global dark-half noise
// estimate, but stream overlapping bands instead of seven full-size planes.
// All filters retain their full support even at an internal boundary.
void cleanShadows(std::vector<float>& rgb,int w,int h,float pxPerMm,float chromaPx,
                  float nrMm,float nrSnr,float nrK,std::vector<float>& tmp,float maxSd=-1){
    const float sc=chromaPx*pxPerMm/111.f, sc2=nrMm*pxPerMm;
    const int margin=gaussianRadius(sc)+3*boxRadius(sc2);
    int rows=(size_t(w)*h>2600000)?std::clamp(2400000/w,384,1088):h;
#ifndef __ANDROID__
    rows=int(tun("SHADOW_ROWS",float(rows)));
#endif
    rows=std::min(h,std::max(rows,margin));
    std::vector<float> Y,bY,bY2,wd,c1,c2,carry,next;
    struct Band {int top,first,end,bottom;};
    auto band=[&](int y){
        int end=std::min(h,y+rows);
        return Band{std::max(0,y-margin),y,end,std::min(h,end+margin)};
    };
    auto input=[&](const Band& s,int y){
        if(y<s.first && !carry.empty())return carry.data()+(size_t)(y-s.top)*w*3;
        return rgb.data()+(size_t)y*w*3;
    };
    auto luminance=[&](const Band& s){
        const int n=s.bottom-s.top;
        Y.resize((size_t)n*w);
        parallelFor(n,[&](int j){
            const float* p=input(s,s.top+j);
            for(int x=0;x<w;x++,p+=3)
                Y[(size_t)j*w+x]=.25f*p[0]+.60f*p[1]+.15f*p[2];
        });
        bY=Y;gaussBlur(bY.data(),w,n,sc,tmp);
        bY2=bY;boxBlur3(bY2.data(),w,n,sc2,tmp);
    };
    float sd1,sd2;
    {
        std::vector<float> lum,r1,r2;
        int y=std::min(3,h-1);
        for(int start=0;start<h;start+=rows){
            auto s=band(start);
            luminance(s);
            // Preserve absolute sampling phase and include each sample once.
            for(;y<s.end;y+=7)for(int x=std::min(3,w-1);x<w;x+=7){
                size_t i=(size_t)(y-s.top)*w+x;
                lum.push_back(bY2[i]);
                r1.push_back(std::abs(Y[i]-bY[i]));
                r2.push_back(std::abs(bY[i]-bY2[i]));
            }
        }
        auto median=[](std::vector<float>& v){
            if(v.empty())return 0.f;
            auto it=v.begin()+v.size()/2;
            std::nth_element(v.begin(),it,v.end());
            return *it;
        };
        auto order=lum;
        float mid=median(order);
        size_t n=0;
        for(size_t i=0;i<lum.size();i++)if(lum[i]<=mid){
            r1[n]=r1[i];r2[n]=r2[i];n++;
        }
        r1.resize(n);r2.resize(n);
        sd1=1.4826f*median(r1);sd2=1.4826f*median(r2);
        if(maxSd>=0){sd1=std::min(sd1,maxSd);sd2=std::min(sd2,maxSd/3);}
    }
    for(int start=0;start<h;start+=rows){
        const auto s=band(start);
        int n=s.bottom-s.top;
        if(rows<h)luminance(s); // for a single band the data are still resident
        wd.resize(Y.size());
        c1.resize(Y.size());
        if(s.end<h)next.assign(rgb.begin()+(size_t)(s.end-margin)*w*3,
                               rgb.begin()+(size_t)s.end*w*3);
        parallelFor(s.end-start,[&](int j){
            size_t i=(size_t)(j+start-s.top)*w;
            for(int x=0;x<w;x++,i++){
                float snr=std::max(bY2[i],0.f)/std::max(sd1,1e-9f);
                float d=std::clamp((nrSnr-snr)/(.6f*nrSnr),0.f,1.f);
                wd[i]=d;
                float d1=Y[i]-bY[i],d2=bY[i]-bY2[i];
                float k1=d1*d1/(d1*d1+nrK*d*sd1*sd1+1e-20f);
                float k2=d2*d2/(d2*d2+nrK*d*sd2*sd2+1e-20f);
                Y[i]=bY2[i]+k2*d2+k1*d1;
            }
        });
        for(int c=0;c<3;c++){
            parallelFor(n,[&](int j){
                const auto* p=input(s,s.top+j);
                for(int x=0;x<w;x++)c1[(size_t)j*w+x]=p[x*3+c];
            });
            gaussBlur(c1.data(),w,n,sc,tmp);
            c2=c1;boxBlur3(c2.data(),w,n,sc2,tmp);
            parallelFor(s.end-start,[&](int j){
                size_t i=(size_t)(j+start-s.top)*w;
                float* p=rgb.data()+(size_t)(j+start)*w*3;
                for(int x=0;x<w;x++,i++){
                    float kf=bY[i]>1e-6f?std::clamp(c1[i]/bY[i],0.f,8.f):1.f;
                    float kc=bY2[i]>1e-6f?std::clamp(c2[i]/bY2[i],0.f,8.f):1.f;
                    p[x*3+c]=Y[i]*(kf+wd[i]*(kc-kf));
                }
            });
        }
        carry.swap(next);
    }
    if(rows<h)std::vector<float>().swap(tmp);
}
