#include "grain_core.cpp"
#include <cassert>
#include <cstdio>
#include <random>
using namespace gc;

int main(){
    RawInfo in;
    in.wb[0]=2; in.wb[3]=1.5f;
    float white[]={.5f,1.f,1.f/1.5f};
    Look l;
    assert(configureSensor(l,in,white));
    for(float v:l.neutralSensor)assert(std::abs(v-1.f/3)<2.e-6f);
    float forward[9];
    ccm2020(in,forward);
    float peakError=0;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        float x=0;
        for(int k=0;k<3;k++)x+=l.toSensor[3*i+k]*forward[3*k+j];
        peakError=std::max(peakError,std::abs(x-(i==j)));
    }
    assert(peakError<1.e-5f);
    RawInfo invalid=in;
    std::fill_n(invalid.ccm,9,1.f/3);
    assert(!configureSensor(l,invalid,white)&&!l.sensorProfile);
    invalid=in;invalid.wb[0]=0;
    assert(!configureSensor(l,invalid,nullptr));
    invalid=in;invalid.ccm[1]=100;
    assert(!configureSensor(l,invalid,nullptr));
#ifndef __FAST_MATH__
    invalid=in;invalid.ccm[0]=std::numeric_limits<float>::quiet_NaN();
    assert(!configureSensor(l,invalid,nullptr));
#endif
    Look h;h.stock=2;
    float bogus[]={1,0,1};
    assert(configureSensor(h,in,bogus));
    assert(!SceneLight(h,6).mobile.table);
    assert(SceneLight(h,8).mobile.amount==.5f);
    h.flicker=true;
    assert(!SceneLight(h,12).mobile.table);
    std::mt19937 rng(27208);
    std::uniform_real_distribution<float> uniform(0,1);
    int n=0;
    for(int stock=0;stock<4;stock++)for(bool known:{false,true})for(bool mains:{false,true})for(int ev:{2,8,13}){
        Look z;z.stock=stock;z.flicker=mains;
        float* anchor=known?white:nullptr;
        sceneWhite(z,in,anchor);
        assert(configureSensor(z,in,anchor));
        SceneLight scene(z,ev);
        if(!scene.mobile.table){assert(stock==2&&!known&&(mains||ev==2));continue;}
        float out[3]={};
        float gray[]={.18f,.18f,.18f};
        float w=scene.mobile.sample(gray,out);
        if(!mains&&ev>=12) {
            printf("stock %d, white %d, support %.6f, midgray %.7f %.7f %.7f\n",
                   stock,known,w,out[0],out[1],out[2]);
            assert(w>.97f);
            for(int c=0;c<(stock==2?1:3);c++)assert(std::abs(out[c]/w-.18f)<.0004f);
        }
        float black[3]{},outside[]={-1,.5f,.5f};
        assert(scene.mobile.sample(black,out)==0.f&&out[0]==0.f&&out[1]==0.f&&out[2]==0.f);
        assert(scene.mobile.sample(outside,out)==0.f&&out[0]==0.f);
        for(int k=0;k<4096;k++){
            float x[]={uniform(rng),uniform(rng),uniform(rng)};
            if(k<8)for(int c=0;c<3;c++)x[c]=(k>>c)&1;
            float rgb[3]{};
            for(int i=0;i<3;i++)for(int j=0;j<3;j++)rgb[i]+=forward[3*i+j]*x[j];
            float a=scene.mobile.sample(rgb,out);
            assert(a>=0&&a<=1&&std::isfinite(a));
            for(float v:out)assert(std::isfinite(v)&&v>=0&&v<20);
            if(stock==2)rgb[0]=rgb[1]=rgb[2]=scene.red(rgb);
            else scene.expose(rgb);
            for(float v:rgb)assert(std::isfinite(v)&&v>=0&&v<20);
            n++;
        }
    }
    printf("Camera matrix closure %.8g. %d samples OK\n",peakError,n);
}
