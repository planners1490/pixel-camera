// Spatial response of the support and the pressure plate. Angular scattering
// and returned fractions are effective parameters, not a measured coating stack.
struct Halation {
    float baseMm=.14f;
    float n=1.48f;
    float scatterMm=.012f;
    float albedo=.3f;
    float plate=.5f;
    float lobe=2.f;
    float nearFraction=0.f;
    float nearMm=.065f;
    float shortNear=-1; // G and B mixture. Negative means the same as R.
};

float fresnelInternal(float th,float n){
    float s=n*std::sin(th);
    if(s>=1) return 1;
    float ct=std::sqrt(1-s*s),ci=std::cos(th);
    float rs=(n*ci-ct)/(n*ci+ct),rp=(n*ct-ci)/(n*ct+ci);
    return .5f*(rs*rs+rp*rp);
}

// A reflected ray must traverse the interface twice. Sum the extra trips
// between plate and support as a geometric series. This stays <=1 even at TIR.
float backReflectance(float th,const Halation& m){
    float F=fresnelInternal(th,m.n);
    return F+m.plate*(1-F)*(1-F)/(1-m.plate*F);
}

// Pack two independent real fields into one complex transform. Blue or
// monochrome shares a transform with the exposed gate. Red and green share
// a second. All three wavelengths keep their own incident radiant exposure.
void returnLight(std::vector<float>& rgb,int w,int h,int channels,float pxPerMm,
                 const Halation& m,const float* blend){
    const int step=std::max(1,(std::max(w,h)+1727)/1728);
    const int sw=(w+step-1)/step,sh=(h+step-1)/step;
    const float scale=pxPerMm/step,diameter=2*m.baseMm*scale;
    const float critical=diameter*std::tan(std::asin(1/m.n));
    const int pad=int(std::ceil(14*critical))+8;
    Grid2 kernel(pow2ceil(sw+pad),pow2ceil(sh+pad));
    const int W=kernel.W,H=kernel.H;
    // rho = 2 d tan(theta), projected solid angle gives cos^3(theta).
    // Integrate over cells near the critical ray, including a subpixel gate.
    const int radius=std::min(pad-1,std::min(W/2-1,H/2-1));
    double sum=0;
    for(int y=-radius;y<=radius;y++) for(int x=-radius;x<=radius;x++){
        float dist=std::hypot(float(x),float(y));
        if(dist>radius) continue;
        const int n=(std::abs(dist-critical)<1.25f || dist<2)?6:1;
        double v=0;
        for(int j=0;j<n;j++) for(int i=0;i<n;i++){
            float dx=x+(i+.5f)/n-.5f,dy=y+(j+.5f)/n-.5f;
            float th=std::atan(std::hypot(dx,dy)/diameter);
            v+=std::pow(std::cos(th),m.lobe+3)*backReflectance(th,m);
        }
        v/=n*n;
        kernel.d[(size_t)((y+H)%H)*W+(x+W)%W]=float(v);
        sum+=v;
    }
    kernel.fft(false);
    // Area-weighted probability of another round trip. The gain is normalized
    // separately, so changing the number of bounces does not re-time the film.
    double mean=0;
    for(int k=0;k<1024;k++){
        float theta=std::acos(std::pow((k+.5f)/1024,1/(m.lobe+1)));
        mean+=backReflectance(theta,m)/1024;
    }
    const float bounce=std::min(.8f,float(mean)*m.albedo);
    const float sigma=scale*m.scatterMm,closeSigma=scale*m.nearMm;
    std::vector<float> kx(W);
    for(int i=0;i<W;i++){
        float u=std::sin(float(M_PI)*i/W);
        kx[i]=2*u*u;
    }
    parallelFor(H,[&](int y){
        float f=std::sin(float(M_PI)*y/H);
        for(int x=0;x<W;x++){
            cf& z=kernel.d[(size_t)y*W+x];
            // Discrete heat kernels stay non-negative even below one pixel.
            float q=kx[x]+2*f*f;
            float v=float(z.real()/sum)*std::exp(-sigma*sigma*q);
            float distant=v*(1-bounce)/(1-bounce*v);
            // Store both real eigenvalues in one complex cell. The two
            // distributions are nonnegative and individually unit-DC.
            z=cf(distant,std::exp(-closeSigma*closeSigma*q));
        }
    });
    Grid2 field(W,H);
    std::vector<float> gate((size_t)sw*sh);
    auto pass=[&](int first,int second){
        std::fill(field.d.begin(),field.d.end(),cf(0,0));
        parallelFor(sh,[&](int y){
            for(int x=0;x<sw;x++){
                float a=0,b=0;
                int count=0;
                for(int j=step*y;j<std::min(h,step*y+step);j++)
                    for(int i=step*x;i<std::min(w,step*x+step);i++){
                        auto* p=rgb.data()+((size_t)j*w+i)*channels;
                        a+=p[first];b+=second<0?1.f:p[second];count++;
                    }
                field.d[(size_t)y*W+x]=cf(a/count,b/count);
            }
        });
        const float near=first>0 && m.shortNear>=0 ? m.shortNear:m.nearFraction;
        field.fft(false);
        parallelFor(H,[&](int y){
            for(int x=0;x<W;x++){
                size_t i=(size_t)y*W+x;
                cf response=kernel.d[i];
                field.d[i]*=response.real()+near*(response.imag()-response.real());
            }
        });
        field.fft(true);
        parallelFor(sh,[&](int y){
            for(int x=0;x<sw;x++){
                cf& v=field.d[(size_t)y*W+x];
                float& weight=gate[(size_t)y*sw+x];
                if(second<0) weight=1/std::max(.01f,v.imag());
                v*=weight;
            }
        });
        parallelFor(h,[&](int y){
            float yy=std::clamp((y+.5f)/step-.5f,0.f,float(sh-1));
            int j=int(yy); float v=yy-j;
            for(int x=0;x<w;x++){
                float xx=std::clamp((x+.5f)/step-.5f,0.f,float(sw-1));
                int i=int(xx); float u=xx-i;
                const auto* p=field.d.data()+(size_t)j*W+i;
                cf back=(1-v)*((1-u)*p[0]+u*p[1])+v*((1-u)*p[W]+u*p[W+1]);
                auto* q=rgb.data()+((size_t)y*w+x)*channels;
                q[first]+=blend[first]*(std::max(0.f,back.real())-q[first]);
                if(second>=0) q[second]+=blend[second]*(std::max(0.f,back.imag())-q[second]);
            }
        });
    };
    // The second component is a constant gate when a kernel changes.
    // Dividing by its response preserves uniform exposure even at corners.
    pass(channels-1,-1);
    if(channels==3){
        if(m.shortNear>=0 && m.shortNear!=m.nearFraction){
            pass(1,-1);
            pass(0,-1);
        } else pass(0,1);
    }
}
