// This is the inverse of the *camera processing matrix*, not an inverse
// of the spectral sensitivity. It simply recovers the already measured
// three white-scaled channels from linear 2020 after merge and denoising.
#include "mobile_data.inc"
static_assert(std::size(mobileTable)==std::size(sources)+1);
static_assert(std::size(mobileWhite)==std::size(mobileTable));
struct MobileResponse {
    float toSensor[9]{};
    std::unique_ptr<float[][4]> table;
    float sourceTrust=0;
    float amount=0;

    MobileResponse(const Look& l,float ev) {
        if(!l.sensorProfile)return;
        std::copy_n(l.toSensor,9,toSensor);
        const bool tungsten=l.stock==1;
        const bool known=l.neutralSensor[0]>0 && l.neutralSensor[1]>0 && l.neutralSensor[2]>0;
        // The broad-only red estimator degrades in line spectra. Retain the
        // original HIE estimator in dark scenes without a valid neutral.
        amount=(!known && l.stock==2) ? (l.flicker?0.f:std::clamp((ev-6.f)/4.f,0.f,1.f)):1.f;
        if(!(amount>0))return;
        constexpr int count=std::size(mobileTable);
        float weight[count]{};
        weight[0]=1;
        if(known) {
            float dim=std::clamp((10.f-ev)/4.f,0.f,1.f);
            dim=dim*dim*(3-2*dim);
            constexpr float day[]={.66f,.28f,.025f,.025f,.01f};
            constexpr float night[]={.10f,.32f,.30f,.21f,.07f};
            constexpr float mains[]={.025f,.10f,.31f,.46f,.105f};
            constexpr int familyCount[]={3,3,5,5,3};
            float d[count]{},minD=10;
            for(int k=1;k<count;k++){
                for(int c=0;c<3;c++) {
                    float x=l.neutralSensor[c]-mobileWhite[k][(tungsten?3:0)+c];
                    d[k]+=x*x;
                }
                minD=std::min(minD,d[k]);
            }
            float total=0;
            for(int k=1;k<count;k++){
                int f=sources[k-1].family;
                float prior=l.flicker?mains[f]:(day[f]+dim*(night[f]-day[f]));
                weight[k]=prior/familyCount[f]*std::exp((minD-d[k])/(2*.010f*.010f));
                total+=weight[k];
            }
            // Do not interpret a neutral point as an exact lamp spectrum.
            sourceTrust=.92f*std::exp(-minD/(2*.045f*.045f));
            for(int k=1;k<count;k++)weight[k]*=sourceTrust/total;
            weight[0]=1-sourceTrust;
        }
        int start=tungsten?7:l.stock==3?4:l.stock==2?3:0;
        int support=tungsten?11:10;
        int channels=l.stock==2?1:3;
        table=std::make_unique<float[][4]>(3267);
        for(int k=0;k<count;k++) {
            if(weight[k]<1.e-8f)continue;
            float s=weight[k]*amount;
            for(int i=0;i<3267;i++) {
                const auto& src=mobileTable[k][i];
                for(int c=0;c<channels;c++){
                    float q=src[start+c]*(1.f/18000.f);
                    table[i][c]+=s*q*q;
                }
                table[i][3]+=s*(src[support]*(1.f/65535.f));
            }
        }
        // Unlit reference white must remain a diffuser under the stock's
        // reference source. Preserve colour casts when other lights apply.
        float d=0;
        for(float v:l.neutralSensor)d+=(v-1.f/3)*(v-1.f/3);
        if(known && !l.flicker && d<.003f) {
            float strength=std::exp(-d/(2*.016f*.016f));
            float scale[3]={};
            for(int c=0;c<channels;c++)scale[c]=table[1088][3]/std::max(1.e-5f,table[1088][c])-1;
            for(int i=0;i<3267;i++) {
                float x=(i%33)/32.f,y=((i%1089)/33)/32.f;
                float s=1/(1+x+y),a=s-1.f/3,b=x*s-1.f/3,c=y*s-1.f/3;
                float correction=strength*std::exp(-(a*a+b*b+c*c)/(2*.045f*.045f));
                for(int j=0;j<channels;j++)table[i][j]*=1+correction*scale[j];
            }
        }
    }

    // Premultiplied exposure and weight. Zero-weight areas preserve the
    // original physically integrated estimator, including saturated colours.
    float sample(const float* p,float* out) const {
        float z[3];
        for(int i=0;i<3;i++)
            z[i]=toSensor[i*3]*p[0]+toSensor[i*3+1]*p[1]+toSensor[i*3+2]*p[2];
        float peak=std::max({z[0],z[1],z[2]});
        if(!(peak>1.e-9f) || std::min({z[0],z[1],z[2]})<0){
            std::fill_n(out,3,0.f);
            return 0;
        }
        return std::clamp(face(z,table.get(),out)/peak,0.f,1.f);
    }
};

