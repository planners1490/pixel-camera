// Censored sources on a 36 mm gate. Values are effective *returned layer
// exposures* calibrated against scans, not recovered scene RGB or base albedo.
// A clipped pixel alone gives no upper bound. Use a bounded prior conditioned
// on nearby well occupancy, the spectrum of the unsaturated skirt, and the
// amount of additional light actually captured in shorter exposures.
namespace {
inline float tRamp(float x,float a,float b) {
    float u=std::clamp((x-a)/(b-a),0.f,1.f);
    return u*u*(3.f-2.f*u);
}

struct TungstenReturn {
    // In a bright extended field a clipped core no longer supports the
    // isolated-source exposure prior. Retain the measured optical return.
    static float isolatedFraction(float occupancy) {
        return 1.f-tRamp(occupancy,.26f,.56f);
    }
    struct SourceCell {int x; float nearR,farR,nearG,farG,tightR,line,shortB,broadR,lineTint,resolvedR,causticR,extR,core,rim,haze,neutral,cone,cool; float returned[10]; bool multi;};
    struct Beam {float r=0,g=0,line=0,b=0,oblique=0;};
    struct Radial {float nearR,tir,nearG,tight,lineNear,lineTir,resolved,caustic,diffuse,second; float basis[5];};
    int sw=0,sh=0,step=2;
    std::vector<Beam> map;
    bool active() const {return !map.empty();}

    // Outside the negative the incident field is zero. Normalise over
    // the whole PSF, never over just the visible piece of a cropped halo.
    static std::vector<Radial> kernel(float scale,int radius) {
        const int side=2*radius+1;
        std::vector<Radial> k(size_t(side)*side);
        float depth=tun("HR_DEPTH",.1475f),index=1.48f;
        float plate=.002f,lobe=tun("HR_LOBE",4.2f);
        float sr=tun("HR_SR",.064f),sg=tun("HR_SG",.135f);
        // Back of a film base. A ray moves rho = 2*d*tan(theta).
        // cos^3 converts solid angle to film area. The extra exponent is
        // effective obliquity attenuation of the emulsion/support path.
        const float width=tun("HR_TIGHT",.0335f);
        // An effective narrow-band return. The same support interface
        // fixes the critical angle. Fit scatter width and long-path
        // attenuation separately from broadband lighting.
        float srLine=tun("HR_LSR",.0664f),atten=tun("HR_LATT",.67f);
        double sl0=0,sl1=0,sw0=0,sc0=0,sd0=0,ss0=0;
        const float widePower=tun("HR_ANG",1.85f);
        const float wideSigma=tun("HR_VEIL",.165f);
        const float rim=2*depth/std::sqrt(index*index-1);
        const float secondWidth=tun("HR_DW",.062f);
        const float angularLoss=tun("HR_CA",4.2f);
        double sr0=0,sg0=0,st0=0,tight0=0;
        // Relative to the critical displacement, parameterise short
        // scatter, the subcritical wing and longer angular returns. These
        // are effective basis functions of the scan, not distinct surfaces.
        const float distance[5]={0,.533f*rim,0,tun("DR_RAD",1.202f)*rim,tun("DR_FAR",1.516f)*rim};
        const float widthMm[5]={tun("DR_T",.047f),tun("DR_W",.022f),tun("DR_H",.118f),tun("DR_C",.028f),tun("DR_D",.034f)};
        double area[5]={};
        for(int y=-radius;y<=radius;y++)for(int x=-radius;x<=radius;x++){
            auto& z=k[(y+radius)*side+x+radius];
            float r2=(x*x+y*y)/(scale*scale);
            for(int i=0;i<5;i++){
                float u=(std::sqrt(r2)-distance[i])/std::hypot(widthMm[i],.288675f/scale);
                z.basis[i]=std::exp(-.5f*u*u);area[i]+=z.basis[i];
            }
            z.nearR=std::exp(-.5f*r2/(sr*sr));
            z.nearG=std::exp(-.5f*r2/(sg*sg));
            z.tight=std::exp(-.5f*r2/(width*width));
            z.lineNear=std::exp(-.5f*r2/(srLine*srLine));
            sl0+=z.lineNear;
            // Extended lights can resolve a second traversal of the
            // support. Approximate the returning cone after scattering.
            // Roll off smoothly before the edge of the finite kernel.
            float dr=std::sqrt(r2)-2*rim;
            z.diffuse=std::exp(-.5f*dr*dr/(wideSigma*wideSigma))
                     *(1.f-tRamp(std::sqrt(r2),.66f,.86f));
            sd0+=z.diffuse;
            // Two angularly decorrelated traversals have RMS displacement
            // sqrt(2) times that of one critical ray. Approximate the
            // angular distribution after emulsion scattering.
            float delta=(std::sqrt(r2)-1.41421356f*rim)/secondWidth;
            z.second=std::exp(-.5f*delta*delta);ss0+=z.second;
            tight0+=z.tight;
            sr0+=z.nearR;sg0+=z.nearG;
            int n=std::abs(std::sqrt(r2)-2*depth/std::sqrt(index*index-1))*scale<2.f?6:1;
            double v=0;
            for(int j=0;j<n;j++)for(int i=0;i<n;i++){
                float px=x+(i+.5f)/n-.5f,py=y+(j+.5f)/n-.5f;
                float angle=std::atan(std::hypot(px,py)/(2*depth*scale));
                float f=fresnelInternal(angle,index);
                v+=std::pow(std::cos(angle),3.f+lobe)*(f+plate*(1-f)*(1-f)/(1-plate*f));
            }
            z.tir=float(v/(n*n));
        }
        // Scatter along the longer path, prior to wavelength mixing.
        float sigma=tun("HR_DIFF",.016f)*scale;
        std::vector<float> tmp(k.size());
        int rad=std::max(1,int(std::ceil(3.5f*sigma)));
        std::vector<float> blur(rad+1);
        for(int i=0;i<=rad;i++)blur[i]=std::exp(-.5f*i*i/(sigma*sigma));
        for(int y=0;y<side;y++)for(int x=0;x<side;x++)
            for(int i=std::max(-x,-rad);i<=std::min(side-1-x,rad);i++)
                tmp[y*side+x]+=k[y*side+x+i].tir*blur[std::abs(i)];
        for(int y=0;y<side;y++)for(int x=0;x<side;x++){
            float v=0;
            for(int j=std::max(-y,-rad);j<=std::min(side-1-y,rad);j++)
                v+=tmp[(y+j)*side+x]*blur[std::abs(j)];
            k[y*side+x].tir=v;st0+=v;
            // Excess path relative to the critical ray, in base thicknesses.
            float rho=std::hypot(float(x-radius),float(y-radius))/(scale*2*depth);
            float path=std::sqrt(1+rho*rho)-index/std::sqrt(index*index-1);
            float line=v*std::exp(-atten*std::max(0.f,path));
            auto& z=k[y*side+x];
            z.lineTir=line;sl1+=line;
            // Preserve the critical angle while fitting angular transmission
            // to the spectrum of resolved broadband emitters.
            z.resolved=v*std::pow(1+rho*rho,-.5f*widePower);
            sw0+=z.resolved;
            // More selective long-wave path: only the vicinity of total
            // reflection survives. Use the same scattering thickness.
            float sd=sigma/scale;
            float incident=tRamp(2*depth*rho,rim-1.7f*sd,rim+1.7f*sd);
            z.caustic=v*incident*std::exp(-angularLoss*std::max(0.f,path));
            sc0+=z.caustic;
        }
        for(auto& z:k){
            for(int i=0;i<5;i++)z.basis[i]/=float(std::max(1.e-30,area[i]));
            z.nearR/=float(sr0);z.nearG/=float(sg0);z.tir/=float(st0);z.tight/=float(tight0);
            z.lineNear/=float(sl0);z.lineTir/=float(sl1);
            z.caustic=sc0>1.e-19?z.caustic/float(sc0):z.lineTir;
            z.resolved/=float(sw0);z.diffuse/=float(sd0);
            z.second=ss0>1.e-19?z.second/float(ss0):z.tir;
        }
        return k;
    }

    // An unresolved broadband core can be fully clipped even when none of
    // the surrounding wells is near white. Recover a *distribution* of
    // layer doses from its unsaturated fringe and the ambient colour.
    // Features are dimensionless, evaluated on the original CFA grid.
    struct Fringe { float feature[16]={}; float support=0, isolation=1; };
    template<typename Cell,typename Site,typename Map>
    static Fringe sampleFringe(int x,int y,int nw,int nh,int width,float scale,
                            const float* scene,Cell cell,Site site,Map toPixel) {
        Fringe result;
        int reach=std::max(2,int(std::ceil(.20f*scale)));
        if(x<reach||y<reach||x+reach>=nw||y+reach>=nh)return result;
        float base[3]={},sum[3]={},n=0,lit=0,q=0,qq=0,full=0,triplet=0,total=0,periphery=0;
        for(int j=-reach;j<=reach;j++)for(int i=-reach;i<=reach;i++){
            float rr=(i*i+j*j)/(scale*scale);
            if(rr>.0400f)continue;
            float v,low=cell(x+i,y+j,v);
            if(rr<=.015625f){
                full+=tRamp(low,.68f,.91f);
                // If a single colour is underexposed, the other three
                // wells can still constrain a clipped warm point source.
                triplet+=tRamp((4*v-std::clamp(low,0.f,1.f))/3,.83f,.97f)
                        *tRamp(low,.08f,.18f);
                total+=site(x+i,y+j,v);
                if(rr>.009f)periphery+=v*v;
                continue;
            }
            int at=toPixel(x+i,y+j);
            if(at<0)return result;
            for(int o:{0,3,width*3,width*3+3})
                for(int c=0;c<3;c++)base[c]+=.25f*std::max(0.f,scene[at+o+c]);
            q+=v;qq+=v*v;n++;
        }
        if(n<4 || total<=0)return result;
        float rad=std::sqrt(total*.318309886f)/scale;
        float multi=std::max(full,.72f*triplet);
        float fraction=std::max(full,.34f*triplet)/std::max(1.f,total);
        float valid=tRamp(multi,.25f,1.65f)*tRamp(fraction,.062f,.21f)
                   *tRamp(rad,.018f,.028f)*(1.f-tRamp(rad,.086f,.104f));
        if(valid<=0)return result;
        float ambient=0;
        for(auto& b:base){b/=n;ambient+=b/3;}
        for(int j=-reach;j<=reach;j++)for(int i=-reach;i<=reach;i++){
            float rr=(i*i+j*j)/(scale*scale);
            if(rr>.013f)continue;
            float v;cell(x+i,y+j,v);
            float wt=tRamp(v-ambient*.45f,.015f,.135f)*(1.f-tRamp(v,.58f,.88f));
            if(wt<=0)continue;
            int at=toPixel(x+i,y+j);
            if(at<0)return result;
            for(int o:{0,3,width*3,width*3+3})
                for(int c=0;c<3;c++)sum[c]+=.25f*wt*(std::max(0.f,scene[at+o+c])-base[c]);
            lit+=wt;
        }
        if(lit<=.3f)return result;
        for(auto& s:sum)s=std::max(.001f,s/lit);
        float mean=q/n,deviation=std::sqrt(std::max(0.f,qq/n-mean*mean));
        auto stop=[](float a,float b){return std::log2((a+.0005f)/(b+.0005f));};
        float* f=result.feature;
        f[0]=(rad-.060f)*55.f;
        f[1]=(fraction-.55f)*5.f;
        f[2]=(stop(sum[0],sum[1])-.38f)*2.f;
        f[3]=stop(sum[0],sum[2])+.30f;
        f[4]=stop(base[0],base[1])-.4f;
        f[5]=stop(base[2],base[1])+.3f;
        f[6]=.5f*stop(ambient,.027f);
        f[7]=3*(deviation/(.005f+mean)-.28f);
        f[8]=.5f*stop(lit/(scale*scale),.009f);
        // Second moments of the saturated footprint, then angular statistics
        // of the surrounding illumination. Use unprocessed well values for
        // geometry, linear scene values for colour. No film output feedback.
        float mx=0,my=0,xx=0,xy=0,yy=0;
        for(int j=-reach;j<=reach;j++)for(int i=-reach;i<=reach;i++){
            if(i*i+j*j>.015625f*scale*scale)continue;
            float v;cell(x+i,y+j,v);
            float m=site(x+i,y+j,v);
            mx+=m*i;my+=m*j;xx+=m*i*i;xy+=m*i*j;yy+=m*j*j;
        }
        xx=xx*total-mx*mx;xy=xy*total-mx*my;yy=yy*total-my*my;
        f[9]=5.f*(std::hypot(xx-yy,2*xy)/std::max(1.f,xx+yy)-.25f);
        // Do not assign a separate full point-source dose to every
        // fragment in a string of lights. Count competing wells until
        // their integrated area consumes the entire missing-flux budget.
        int reach2=int(std::ceil(.49f*scale));
        if(x<reach2||y<reach2||x+reach2>=nw||y+reach2>=nh)return Fringe{};
        float neighbours=0;
        const float crowded=.0015f*scale*scale;
        for(int j=-reach2;j<=reach2 && neighbours<crowded;j++){
            for(int i=-reach2;i<=reach2;i++){
                float rr=(i*i+j*j)/(scale*scale);
                if(rr<.0196f||rr>.2401f)continue;
                float v;cell(x+i,y+j,v);
                neighbours+=site(x+i,y+j,v);
            }
        }
        result.isolation=1.f-tRamp(neighbours/crowded,.0f,1.f);
        // Sample outside the expected first return. Sort by luminance
        // so that isolated bright neighbours don't bias the dark side.
        float surround[16],chroma=0,red=0,blue=0,ry=0,by=0;
        float variation=0,avg=0;
        for(int j=0;j<16;j++){
            float phi=.39269908f*j;
            int u=x+int(std::round(.53f*scale*std::cos(phi)));
            int v=y+int(std::round(.53f*scale*std::sin(phi)));
            if(u<0||v<0||u>=nw||v>=nh)return Fringe{};
            int at=toPixel(u,v);
            if(at<0)return Fringe{};
            float c[3]={};
            for(int o:{0,3,width*3,width*3+3})for(int l=0;l<3;l++)
                c[l]+=.25f*std::max(0.f,scene[at+o+l]);
            float r=std::sqrt(c[0]),g=std::sqrt(c[1]),b=std::sqrt(c[2]);
            float l=(r+2*g+b)*.25f;
            red+=r-g;blue+=b-g;chroma+=(r-g)*(r-g)+(b-g)*(b-g);
            ry+=r;by+=b;
            surround[j]=l;avg+=l;
        }
        for(int j=0;j<16;j++)variation+=std::abs(surround[j]-surround[(j+1)%16]);
        std::sort(surround,surround+16);
        f[10]=10.f*(surround[3]-.135f);
        f[11]=5.f*(surround[13]-.30f);
        f[12]=4.f*(variation/(.16f+avg)-.25f);
        f[13]=10.f*(std::sqrt(std::max(0.f,chroma/16-(red*red+blue*blue)/256))-.085f);
        f[14]=red/(.04f+ry)*3;
        f[15]=blue/(.04f+by)*3;
        for(auto& value:result.feature)value=std::clamp(value,-2.5f,2.5f);
        result.support=valid*tRamp(lit,.3f,1.8f)*(1.f-tRamp(deviation,.055f,.113f))
                      *(1.f-tRamp(periphery/(scale*scale),.003f,.007f));
        return result;
    }
    struct ReturnFit {float weight=0,flux[10]={};};
    static ReturnFit estimate(const Fringe& f){
        ReturnFit r;
        if(f.support<=0)return r;
        const float* x=f.feature;
        float broadband=(1.f-tRamp(std::abs(x[2]),1.37f,1.97f))
                        *(1.f-tRamp(std::abs(x[3]),1.45f,2.01f));
        // A saturated short-wave layer can rescue a warm shoulder.
        broadband+=tRamp(x[1],-.42f,.42f)*(1-broadband)*(1-tRamp(std::abs(x[3]),.74f,1.36f));
        broadband*=1.f-tRamp(std::abs(x[2]),2.08f,2.44f);
        if(broadband<=0)return r;
        // A large illuminated skirt and broad saturated footprint give
        // stronger evidence for the resolved-light model. Don't let
        // the absence of a small-source estimate cancel that return.
        float resolved=tRamp(x[0],.48f,1.15f)*tRamp(x[8],.06f,.58f);
        r.weight=f.support*broadband*(1.f-resolved);
        if(f.isolation<=0)return r;
        // Fixed independent Rademacher projections with a common
        // bandwidth. The two ridge fits estimate a visibility margin
        // and mean contrast. Neither is a calibrated probability.
        static constexpr uint16_t direction[]={
            0xad84, 0x9efc, 0x356d, 0x148d, 0x4fac, 0xa11b, 0x3c1f, 0x11bb, 0x3553, 0x2c90, 0xfe2c, 0x3b5d,
            0x146e, 0x494c, 0x1214, 0x100b, 0x4871, 0xa551, 0xa278, 0x7c79, 0xa890, 0xdc99, 0xc20e, 0xeb46,
            0x9a95, 0x9624, 0x4a86, 0xdc9b, 0x02f6, 0x6017, 0x0841, 0x835d, 0x37db, 0x0fec, 0xfee5, 0x37e8,
            0x4ed8, 0x1bfe, 0x3294, 0x1962, 0x1454, 0xdb68, 0xe9e4, 0xf65a, 0x7f8c, 0x5948, 0x1baf, 0x0ebb,
            0x2e23, 0x0d1b, 0x40f5, 0x4453, 0xf04b, 0x0196, 0x6757, 0xd50b, 0xbcc3, 0xf971, 0xdf4b, 0x4586,
            0x9d1c, 0x78c4, 0xad21, 0x8703, 0xf52f, 0xef62, 0xd34a, 0x2b0e, 0x9385, 0x1763, 0x48c6, 0x7bd9,
            0x22a2, 0xa296, 0x1309, 0xdb10, 0x6b56, 0x9f00, 0xac60, 0xe0df, 0x4e36, 0x389e, 0x58ef, 0x65a6,
            0xe660, 0xcaf8, 0xa107, 0x9d8f, 0xa731, 0x15a5, 0x0708, 0x882d, 0x99a3, 0xb6ee, 0xc3d2, 0x656d,
            0x36cd, 0x79da, 0x6979, 0xcf85, 0x2099, 0x6c9a, 0x6f19, 0xe974, 0xafae, 0xc010, 0xfc8f, 0x4ff2,
            0x1c53, 0x3491, 0x5c1f, 0x722a, 0x7c9d, 0x9c87, 0xf8fc, 0x1613, 0xdfe4, 0x2c7c, 0x801f, 0xcadd,
            0x03c3, 0xc4ca, 0xe888, 0x4b1a, 0x9bad, 0x3ec2, 0x9955, 0xedc9};
        static constexpr float visibility[]={
            -1.25668856f, -0.05014637f, -0.06431967f, -0.03104890f, 0.02038997f, 0.09798310f, -0.20385352f, -0.02076001f,
            0.14429901f, -0.24803681f, -0.07713425f, 0.04791873f, -0.14791658f, 0.40357277f, 0.30407506f, 0.21039488f,
            -0.05329606f, -0.02787157f, 0.00936151f, -0.09010823f, -0.21709289f, -0.06532955f, 0.18874022f, -0.02334519f,
            0.22818789f, 0.02047230f, -0.03282727f, -0.05770200f, 0.45709998f, -0.12156171f, -0.26279178f, -0.07972254f,
            0.29097613f, 0.05871451f, -0.15436027f, 0.08583043f, 0.06936493f, 0.05475174f, -0.08631817f, 0.06733328f,
            0.19915954f, 0.06937486f, 0.04748462f, 0.17062617f, -0.09655291f, -0.04062430f, -0.07501209f, -0.16870499f,
            -0.26653846f, -0.08828969f, 0.15108240f, 0.02654100f, 0.02118816f, 0.03871441f, -0.08737534f, -0.01685065f,
            -0.01797487f, 0.09115120f, -0.00546554f, -0.11079973f, -0.13368747f, 0.25016028f, 0.02259198f, -0.03128101f,
            0.00493563f, 0.24525303f, -0.15287425f, -0.06641158f, 0.00209419f, -0.01344457f, 0.01232687f, 0.14620954f,
            -0.01244311f, 0.01776480f, -0.07887915f, -0.10514531f, 0.04635834f, 0.01936316f, -0.01140134f, -0.08710582f,
            -0.01933293f, -0.18037548f, 0.16889602f, 0.02707290f, 0.01547431f, -0.11225783f, 0.16172005f, -0.02230723f,
            0.07975092f, 0.03312106f, 0.07055468f, 0.10325578f, -0.03771892f, 0.16355286f, 0.01013575f, 0.04027284f,
            0.02424966f, -0.04845154f, 0.08628850f, -0.03291418f, -0.04941118f, -0.02499448f, 0.16183764f, 0.07776663f,
            0.04886780f, -0.05951883f, -0.07715965f, -0.04832580f, 0.13978487f, -0.00731674f, -0.02901585f, 0.01386437f,
            -0.06015251f, 0.09109461f, 0.04169198f, -0.03501901f, -0.02303461f, -0.01765043f, -0.03228497f, -0.00835123f,
            0.08310540f, 0.07366983f, -0.02643076f, 0.05549386f, -0.08158507f, -0.05632983f, -0.02502705f, -0.12278847f,
            0.07551733f, 0.08378381f, 0.09856077f, 0.04206750f, 0.13684387f, 0.02030777f, -0.03395468f, 0.05904104f,
            0.05218352f, -0.07598757f, 0.02821279f, 0.09569388f, 0.03492611f, -0.18432508f, 0.15800428f, -0.03449724f,
            0.09926884f, -0.04055716f, -0.09044801f, -0.10289594f, 0.01723279f, 0.21702605f, 0.06752443f, -0.05503232f,
            0.13816970f, -0.02619991f, 0.08702961f, -0.01750175f, -0.12867340f, 0.01621090f, -0.10155128f, -0.05433195f,
            0.06213709f, -0.03092580f, -0.09953991f, 0.08067671f, -0.13735017f, 0.02710022f, -0.20285087f, -0.03168422f,
            0.04580915f, -0.07947395f, -0.16543114f, -0.14911618f, 0.13706618f, -0.04894300f, 0.00479608f, 0.05721496f,
            -0.15087867f, 0.07155512f, -0.02917549f, 0.08808843f, -0.09216481f, -0.02571002f, -0.00411426f, -0.03691231f,
            0.13568144f, 0.01303391f, 0.06434522f, 0.01220073f, -0.05726921f, -0.14215270f, -0.00535377f, -0.22430653f,
            -0.04502830f, -0.01563188f, 0.01640598f, 0.00224135f, 0.07923787f, 0.08253199f, 0.10472565f, 0.07991734f,
            -0.09305077f, 0.00134902f, -0.04140781f, 0.04827074f, 0.04223808f, -0.09461453f, 0.01543996f, 0.10539992f,
            -0.20180170f, 0.04028556f, -0.11417988f, -0.01497771f, -0.05563467f, 0.23260486f, -0.09618617f, -0.03648520f,
            0.16924053f, 0.08822966f, -0.01130604f, 0.02058825f, 0.00989669f, -0.06344732f, 0.00146587f, -0.02567029f,
            -0.16680738f, -0.01323533f, -0.01066013f, 0.11286696f, -0.08166666f, 0.01275503f, -0.03528063f, -0.00103790f,
            0.00613972f, 0.01423333f, 0.06015987f, -0.03501124f, -0.05432428f, 0.08194583f, -0.02660724f, -0.00576384f,
            0.08310670f, -0.20736580f, 0.16525040f, -0.09874091f, 0.05454908f, 0.06719441f, -0.05495135f,
            0.06892697f, 0.04858359f, 0.15703066f, 0.11972914f, -0.01385373f, -0.07355295f, -0.06067036f,
            -0.03437952f, -0.09711983f, -0.00454971f, 0.01837133f, 0.06682272f, -0.18836521f, -0.18676244f,
            -0.01792662f, -0.02553512f, 0.00916853f, -0.02634576f, -0.05315307f, -0.00597229f, 0.10426229f,
            0.12713408f, 0.04006233f, -0.05041929f, 0.06379316f, -0.09876025f, 0.01503208f, 0.00552928f,
            -0.19137758f, -0.03482399f, -0.14105340f, -0.05282565f, 0.04538834f, 0.01298887f, -0.18507692f,
            -0.08433314f, -0.03635887f, 0.11648467f, 0.01797699f, -0.14807122f, 0.08819893f, -0.17392604f};
        static constexpr float contrast[]={
            0.46046799f, 0.04145375f, -0.02153090f, 0.04427522f, 0.13489598f, -0.10739944f, 0.01712820f, -0.05529714f,
            0.07121868f, 0.03982333f, -0.01090287f, 0.03715511f, -0.06230541f, 0.00995422f, 0.07476519f, 0.03034408f,
            0.01342324f, -0.06805535f, -0.02176414f, -0.08159929f, -0.02325767f, 0.06124988f, 0.01520401f, -0.14000891f,
            0.06060373f, -0.07698901f, 0.01370816f, -0.11386191f, 0.02424537f, 0.04737124f, -0.05700055f, 0.06436903f,
            0.04428843f, -0.07542119f, 0.03317343f, 0.04607368f, -0.01057522f, 0.03882987f, -0.01889505f, 0.03971850f,
            -0.02694445f, 0.04425603f, 0.07660948f, 0.03255049f, -0.08827101f, -0.04325135f, -0.02108837f, 0.03255159f,
            -0.00337248f, 0.02281147f, -0.01478969f, -0.03308080f, -0.02255169f, 0.01526888f, -0.04125097f, 0.00821346f,
            -0.01323637f, -0.03997047f, -0.00876494f, -0.01974278f, -0.01746086f, -0.01151375f, -0.02026886f, -0.02387771f,
            -0.06228177f, -0.01087767f, 0.00616787f, -0.01751522f, -0.00893746f, 0.02568395f, 0.03255778f, -0.03566441f,
            0.03807503f, 0.03072397f, 0.01583780f, 0.07247564f, -0.03557019f, 0.02897002f, -0.01918696f, 0.02868809f,
            0.10932555f, -0.04308479f, 0.04191603f, -0.01957413f, -0.02510403f, -0.00981731f, 0.00602821f, -0.01018133f,
            0.01401975f, -0.00174178f, 0.02177313f, -0.01952497f, 0.04191804f, 0.01506166f, -0.02638333f, -0.01435207f,
            0.01296547f, -0.01127257f, 0.03531781f, 0.02857988f, -0.00881779f, 0.01673803f, 0.01857097f, 0.04981868f,
            0.03224424f, -0.02538510f, 0.02957242f, -0.00314958f, -0.01780531f, 0.04035787f, -0.00299977f, -0.02239849f,
            -0.02491429f, 0.06788102f, -0.08634037f, -0.04116492f, -0.03051204f, 0.03530218f, -0.05642592f, -0.02812198f,
            0.02341229f, 0.01239746f, 0.01067067f, 0.03635406f, -0.02901443f, -0.00811732f, 0.04147244f, -0.09114456f,
            0.00375155f, -0.00926938f, 0.03233269f, -0.02258449f, 0.02650844f, -0.05292049f, -0.04248899f, 0.06239478f,
            0.01845719f, -0.07017678f, -0.02540845f, -0.05557692f, -0.03386515f, -0.02707497f, 0.00260612f, -0.03166386f,
            -0.00216347f, -0.01044849f, -0.03295519f, -0.00951752f, -0.05339713f, -0.01719790f, 0.02506755f, -0.02707692f,
            -0.00828084f, 0.04416698f, -0.01354590f, -0.00960442f, -0.00973322f, -0.01040131f, -0.01304201f, 0.01407641f,
            0.00785472f, 0.05900093f, -0.02651380f, 0.01303591f, 0.00448752f, 0.02516522f, -0.01038045f, -0.01057984f,
            -0.03079394f, -0.00624608f, -0.03525457f, -0.00789460f, -0.04178262f, 0.00973854f, 0.08790497f, -0.01040640f,
            0.01314819f, 0.04351877f, -0.00835124f, 0.01778570f, 0.08406632f, -0.05256347f, 0.00810853f, 0.03492368f,
            -0.01009599f, -0.00297671f, -0.02661507f, 0.00873657f, -0.02342732f, -0.05730730f, -0.01563477f, 0.02020795f,
            0.02441691f, 0.00074558f, -0.06238063f, -0.04615906f, 0.01230660f, 0.00412132f, 0.02404602f, 0.02372054f,
            0.03470479f, -0.00630239f, 0.00922806f, -0.02918755f, 0.00535011f, 0.04168922f, -0.04676865f, 0.03225716f,
            0.04971701f, 0.00755795f, -0.02815867f, -0.01714070f, -0.02305409f, 0.07120143f, 0.03640681f, 0.04120188f,
            0.07401294f, -0.00017858f, -0.00149857f, -0.00922338f, 0.03701988f, -0.02433704f, -0.00738451f, 0.02519400f,
            -0.04212288f, 0.04323627f, -0.01023627f, -0.04687211f, 0.02204496f, -0.09257397f, -0.02754930f, 0.00772709f,
            0.01150659f, 0.00223209f, 0.06757341f, -0.00018467f, -0.03403962f, 0.05609043f, -0.01671654f, 0.01284052f,
            -0.00195247f, -0.01337206f, -0.01498398f, 0.01090144f, 0.06966124f, 0.01323138f, -0.01739306f,
            -0.02983897f, -0.07828415f, -0.09277738f, 0.00828833f, 0.00046857f, 0.01269765f, -0.00688079f,
            0.05665591f, -0.02451120f, 0.03413376f, 0.05364105f, 0.00168947f, 0.00675612f, 0.04719174f,
            -0.04945832f, 0.00711302f, 0.02360267f, 0.02914328f, -0.02424313f, 0.06998697f, 0.05383167f,
            -0.03585336f, 0.00447738f, -0.01098591f, 0.00612230f, 0.00427538f, -0.01416525f, -0.01172980f,
            -0.03543348f, -0.08967329f, -0.02522789f, -0.03430584f, -0.00907357f, 0.04255929f, -0.00068693f,
            0.00930599f, 0.03340998f, -0.01990078f, 0.01516369f, -0.03023366f, -0.07783694f, 0.00195444f};
        float score=visibility[0],level=contrast[0];
        auto add=[&](int i,float v){score+=v*visibility[i];level+=v*contrast[i];};
        for(int j=0;j<16;j++){add(1+j,x[j]);add(17+j,std::abs(x[j]));}
        for(int i=0;i<128;i++){
            float d=0;
            for(int j=0;j<16;j++)d+=(direction[i]>>j)&1?x[j]:-x[j];
            add(33+i,std::cos(.5f*d));add(161+i,std::sin(.5f*d));
        }
        // Contrast in the illuminated surround constrains the strength
        // of any unresolved excess. Keep the floor low for warm fields:
        // the direct exposure has already excited the red-sensitive layer.
        float dual=tRamp(score,tun("DR_LO",-.255f),tun("DR_HI",.115f));
        // A rapidly changing angular field suggests competing
        // sources rather than a second independent, bright ring.
        float confusion=tRamp(x[12],.75f,1.32f);
        dual*=1-confusion;
        float source=tRamp(x[0],-2.42f,-1.73f);
        float ambient=tRamp(x[6],-.45f,1.05f);
        float tint=tRamp(x[4],.05f,1.25f);
        float exposure=tRamp(level,.36f,1.50f);
        float warm=tRamp(x[2],.0f,.42f);
        float size=tRamp(x[0],-.55f,.9f);
        float bright=exposure*(.36f+.64f*size);
        float neutral=(1.f-tRamp(x[14],.15f,.78f))*tRamp(x[15],-.96f,-.26f);
        float stretch=tRamp(x[11]-x[10]*.5f,.15f,.66f);
        float clear=1.f-tRamp(x[13],-.12f,.26f);
        float white=neutral*clear*stretch*(1.f-tRamp(x[7],1.12f,1.70f));
        // Only a high luminance contrast with an appreciable
        // modulation of the surround supports a long return. Taper
        // continuously where a blue background biases local colour.
        float modulation=tRamp(x[12],-.25f,.11f);
        float escaped=white*dual*tRamp(x[0],-1.25f,-.3f)*(.18f+.82f*modulation);
        // In a red-saturated field the less exposed green-sensitive
        // layer has the most headroom. Preserve a short green path and
        // a second, highly oblique, broadband term.
        float redField=tRamp(x[10],1.12f,1.96f)*tRamp(x[14],.73f,1.08f);
        dual=std::max(dual,tRamp(score,-.53f,-.16f)*redField);
        float plateau=.74f+.24f*ambient+.26f*tint;
        float core=source*dual*(plateau+.32f*bright);
        // Under high scene contrast, an extended saturated footprint
        // supports more energy in the wings than an isolated red pixel.
        float dark=dual*(1.f-tRamp(x[6],-.72f,.02f))*tRamp(x[7],.4f,1.6f);
        float contour=source*dark*(.32f+.68f*size);
        float cone=source*dual*redField;
        float blueSkirt=tRamp(x[5],.55f,1.2f)*(1.f-tRamp(x[0],-.55f,.34f));
        core*=1.f-.36f*blueSkirt;
        // A cool, nearly uniform background leaves less evidence for a
        // high inner dose than a specular light with a bright shoulder.
        float blue=tRamp(x[15],.15f,.82f)*(1-modulation);
        core*=1.f-.31f*blue;
        r.flux[1]=tun("DR_AM",.00413f)*core;
        r.flux[3]=tun("DR_AF",.0101f)*core;
        float broad=tRamp(level,.31f,1.26f)*(.32f+.68f*warm);
        float diffuse=source*((1.f-dual)*broad+dual*bright*.77f);
        float shoulder=(1-dual)*source*tRamp(level,.35f,.95f)*neutral*clear;
        r.flux[2]=tun("DR_AB",.0064f)*diffuse+.0030f*shoulder;
        r.flux[0]=tun("DR_AC",.00065f)*diffuse;
        r.flux[0]+=tun("DR_WC",.005f)*escaped+tun("DR_RC",.035f)*cone;
        r.flux[2]+=tun("DR_WD",.017f)*escaped;
        r.flux[3]+=tun("DR_WF",.023f)*escaped;
        r.flux[4]+=tun("DR_WL",.005f)*escaped+tun("DR_RF",.011f)*cone;
        float fill=source*(1-dual)*tRamp(-level,.07f,.6f)*tint;
        r.flux[6]=tun("DR_RG",.010f)*cone;
        r.flux[7]=tun("DR_AG",.021f)*fill;
        r.flux[8]=tun("DR_RG2",.022f)*cone;
        r.flux[2]+=.00020f*fill+.007f*contour;
        r.flux[3]+=.011f*contour;
        // A bright shoulder reaching far into the field supports an
        // extended diffuse return, especially when the fringe is blue.
        // In a very dark field spread a fraction of the narrow red
        // caustic into the wider wing, without adding incident light.
        float shoulderLight=dual*tRamp(x[7],.52f,1.82f);
        float veiled=shoulderLight*(1.f-tRamp(x[0],.38f,1.12f));
        float extended=tRamp(x[5],.5f,1.65f);
        veiled*=extended;
        float splitEnergy=.13f*veiled*r.flux[3];
        r.flux[3]-=splitEnergy;
        r.flux[4]+=.5f*splitEnergy;
        r.flux[2]+=.5f*splitEnergy+.006f*veiled;
        r.flux[0]+=.0025f*veiled;
        // Spectrally cool, uniform light or a small clipped area in
        // a bright field does not resolve a narrow internal reflection.
        float uncertain=(1.f-tRamp(x[6],-.53f,-.18f))*tRamp(x[5],.48f,1.1f)*tRamp(x[0],.58f,.94f)*(1.f-tRamp(x[11],-.61f,.08f));
        uncertain=std::max(uncertain,(1.f-tRamp(x[0],-.96f,-.46f))*tRamp(x[6],.21f,.62f)*tRamp(x[7],.89f,1.46f));
        float soften=.86f*uncertain;
        r.flux[2]+=soften*(r.flux[1]+r.flux[3]);
        r.flux[1]*=1.f-soften;
        r.flux[3]*=1.f-soften;
        // Avoid an unbounded point estimate above sensor white.

        // Light outside the strong double-peak regime still produces
        // a weak, smooth skirt. Roll off continuously at low contrast.
        float smooth=source*(1-dual)*tRamp(level,.18f,.9f);
        // In broad, spectrally balanced sources allocate the missing
        // flux mainly to the angular lobe instead of the central haze.
        // Preserve the screen's surface integral for each component.
        float balanced=(1-tRamp(std::abs(x[2]),.54f,1.32f))
                      *(1-tRamp(std::abs(x[3]),.46f,1.05f));
        float deflect=balanced*size*(1-dual)*tRamp(level,.11f,.7f);
        r.flux[0]*=1-.91f*deflect;
        r.flux[2]*=1-.35f*deflect;
        r.flux[3]+=.00068f*deflect;
        r.flux[4]+=.0026f*deflect;
        float lift=.0032f*smooth*(1-.63f*deflect);
        r.flux[2]+=lift;
        float energy=0;
        for(float v:r.flux)energy+=v;
        float scale=f.isolation*std::min(1.f,.128f/std::max(1.e-9f,energy));
        for(float& v:r.flux)v*=scale;
        return r;
    }
    void build(const float* scene,int w,int h,const Look& l,float gain,float sceneEV){
        const float* bay=l.haloBayer;
        if(!bay||l.stock!=1||l.halation<=0||w<24||h<24)return;
        const float night=1.f-tRamp(sceneEV,6.f,10.f);
        if(night<=0)return;
        const float ceiling=std::max(1.f,l.haloWhite);
        const int zoom=l.haloZoom==2?2:1;
        const int nw=w/2,nh=h/2;
        const float ppm=std::max(w,h)/36.f;
        // Size, chromaticity and saturation are measured on the sensor.
        // Only the position and footprint are projected onto the print gate.
        const float rawScale=ppm/2;
        const float unresolved=1.f/(zoom*zoom);
        // Co-sited camera samples. No dependence on which CFA phase is red.
        auto cell=[&](int x,int y,float& well) {
            const float* p=bay+size_t(2*y)*w+2*x;
            float f=std::min(std::min(p[0],p[1]),std::min(p[w],p[w+1]));
            auto sat=[](float a){return std::clamp(a,0.f,1.f);};
            well=.25f*(sat(p[0])+sat(p[1])+sat(p[w])+sat(p[w+1]));
            return f;
        };
        auto hotSite=[&](int x,int y,float well){
            const float* p=bay+size_t(2*y)*w+2*x;
            float peak=std::max(std::max(p[0],p[1]),std::max(p[w],p[w+1]));
            return tRamp(peak,.94f,.995f)*tRamp(well,.31f,.57f);
        };
        auto sx=[&](int a){return zoom==1?2*a+.5f:4*a+1.5f-2*((w/4)&~1);};
        auto sy=[&](int a){return zoom==1?2*a+.5f:4*a+1.5f-2*((h/4)&~1);};
        int n=0;bool anyPartial=false;
        for(int y=0;y<nh;y++)for(int x=0;x<nw;x++){
            float well;
            if(sx(x)<0||sx(x)>=w||sy(y)<0||sy(y)>=h)continue;
            if(cell(x,y,well)>.95f)n++;
            else if(!n && !anyPartial && ceiling<=1.001f && hotSite(x,y,well)>0)anyPartial=true;
        }
        if(!n && !anyPartial)return;
        const int small=std::max(1,int(std::round(.16f*rawScale)));
        const int large=std::max(2,int(std::round(.35f*rawScale)));
        // Invariant uniform fields, including at the gate boundary.
        const int stride=nw+1;
        std::vector<double> integral(size_t(stride)*(nh+1),0.);
        for(int y=0;y<nh;y++){
            double sum=0.;
            for(int x=0;x<nw;x++){
                float q;cell(x,y,q);sum+=q*q;
                size_t i=size_t(y+1)*stride+x+1;
                integral[i]=integral[i-stride]+sum;
            }
        }
        auto moment=[&](int x,int y,int radius){
            int a=std::max(0,x-radius),b=std::min(nw,x+radius+1);
            int c=std::max(0,y-radius),d=std::min(nh,y+radius+1);
            const auto* p=&integral[size_t(c)*stride];
            const auto* q=&integral[size_t(d)*stride];
            return float((q[b]-q[a]-p[b]+p[a])/((d-c)*(b-a)));
        };
        const float amount=night*l.halation;
        const float exposure=std::max(.0f,gain);
        const float near0=tun("HR_NEAR",24.5f),wide=tun("HR_FAR",8.42f);
        const float farRollOff=tun("HR_ROLL",.065f);
        const float weak=tun("HR_WEAK",.87f);
        const float smallNear=tun("HR_SMALL",5.6f);
        const float skirtGain=tun("HR_SKIRT",.87f);
        const float cover=tun("HR_COVER",.35f);
        const float inter=tun("HR_BROAD",.39f);
        const float residual=tun("HR_CROWD",.36f);
        const int outer=std::max(large+1,int(std::round(rawScale)));
        const int middle=std::max(large,int(std::round(.65f*rawScale)));
        const float coreG=tun("HR_COREG",1.56f);
        const float nCore=tun("HR_NC",.00715f),nBase=tun("HR_NB",.048f);
        const float nGreen=tun("HR_NG",.0050f),nFar=tun("HR_NF",.252f);
        const float nMix=tun("HR_MX",.008f);
        const float coolBase=tun("DR_COOL",.12f);
        const float coolGreen=tun("DR_GC",.020f);
        const float nDiff=tun("HR_ND",.12f);
        const float redCore=tun("HR_RC",.0067f);
        const float redRim=tun("HR_RI",.0176f);
        const float redScale=tun("HR_RS",.044f);
        const float redHaze=tun("HR_RH",.0110f);
        const float coreGreen=tun("HR_CG",.018f);
        const float rimGreen=tun("HR_RG",.086f);
        const float selective=tun("HR_SE",.27f);
        const float shortB=tun("HR_SB",1.27f);
        const float focusG=tun("HR_FG",.69f);
        const float greenTilt=tun("HR_GT",2.6f);
        const float saturation=tun("HR_SAT",.08f);
        const float selectivity=tun("HR_SELECT",.92f);
        const float shoulder=tun("HR_SH",.02f);
        const float veilShare=tun("HR_SHARE",4.5f);
        const float veilG=tun("HR_VG",.035f);
        const float tintG=tun("HR_TG",-.8f);
        const float skirtReturn=tun("HR_SKY",.23f);
        const float redNear=tun("HR_RN",37.f),redFar=tun("HR_RF",47.6f);
        const float greenNear=tun("HR_GN",3.98f),greenFar=tun("HR_GF",11.3f);
        // Limit the working set and scatter cost even for a full gate of
        // lights. Area bins integrate the CFA flux before convolution.
        const float occupancy=float(n)*zoom*zoom/(nw*nh);
        float density=occupancy>.02f?38.f:occupancy>.0025f?75.f:144.f;
        step=2*std::max(zoom,int(std::ceil(ppm/density)));
        sw=(w+step-1)/step;sh=(h+step-1)/step;
        std::vector<std::vector<SourceCell>> bins(sh);
        std::vector<int> latest(sw,-1),index(sw);
        const float cellArea=float(4*zoom*zoom)/(step*step);
        bool any=false;
        ReturnFit prior;
        int lastX=-1,lastY=-1;
        for(int y=0;y<nh;y++)for(int x=0;x<nw;x++){
            float well,lower=cell(x,y,well),clip=tRamp(lower,.95f,.99f);
            float partial=ceiling<=1.001f && well>.31f?hotSite(x,y,well):0.f;
            if(clip<=0 && partial<=0)continue;
            float cx=sx(x),cy=sy(y);
            if(cx<0||cx>=w||cy<0||cy>=h)continue;
            float power=moment(x,y,small),area=moment(x,y,large);
            // Evaluate the return once per estimated subpixel light centre.
            // A genuine short exposure already contains the missing flux.
            float fitted[10]={},mix=0;
            if(partial>0 && ceiling<=1.001f && area<.085f && power<.22f && rawScale>=15.f){
                float integrated=0,mx=0,my=0;
                int nr=std::max(2,int(std::ceil(.15f*rawScale)));
                for(int j=std::max(0,y-nr);j<=std::min(nh-1,y+nr);j++)
                for(int i=std::max(0,x-nr);i<=std::min(nw-1,x+nr);i++){
                    float v;cell(i,j,v);
                    float m=hotSite(i,j,v);
                    integrated+=m;mx+=m*(i-x);my+=m*(j-y);
                }
                if(integrated>2.f && integrated<.031f*rawScale*rawScale){
                    int ax=x+int(std::round(mx/integrated)),ay=y+int(std::round(my/integrated));
                    if(ax!=lastX || ay!=lastY){
                        lastX=ax;lastY=ay;
                        auto fringe=sampleFringe(ax,ay,nw,nh,w,rawScale,scene,cell,hotSite,[&](int u,int v){
                            int px=int(sx(u)),py=int(sy(v));
                            return px<0||py<0||px+1>=w||py+1>=h?-1:3*(px+py*w);
                        });
                        prior=estimate(fringe);
                    }
                    mix=prior.weight*(1.f-tRamp(area,.067f,.085f))*(1.f-tRamp(power,.192f,.22f));
                    float norm=mix*amount*unresolved*partial*rawScale*rawScale/integrated;
                    for(int c=0;c<10;c++)fitted[c]=norm*prior.flux[c];
                }
            }
            if(clip<=0 && mix<=0 && (area>=.052f || power>=.19f))continue;
            if(area>=.90f)continue;
            // Saturated red emitters often clip only one photosite in the
            // Bayer cell. Accumulate the censored area before estimating
            // integrated flux. This makes a source one exposure estimate
            // rather than a collection of equally powerful point sources.
            float spectral=0,coreDose=0,rimDose=0,hazeDose=0,neutral=0,cone=0,cool=0;
            if(partial>0 && area<.052f && power<.19f && ceiling<=1.001f){
                float nr=0,ng=0,nb=0,ws=0,mass=0,halo=0,ns=0,full=0;
                float centerX=0,centerY=0;
                for(int j=std::max(0,y-small);j<=std::min(nh-1,y+small);j++)
                for(int i=std::max(0,x-small);i<=std::min(nw-1,x+small);i++){
                    int ix=int(sx(i)),iy=int(sy(j));
                    if(ix<0||ix+1>=w||iy<0||iy+1>=h)continue;
                    float v;float minWell=cell(i,j,v);full+=tRamp(minWell,.88f,.99f);
                    float site=hotSite(i,j,v);
                    mass+=site;
                    centerX+=site*(i-x);centerY+=site*(j-y);
                    if(float((j-y)*(j-y)+(i-x)*(i-x))>.010f*rawScale*rawScale){
                        halo+=std::min(v,.10f);ns++;
                    }
                    float wt=tRamp(v,.006f,.045f)*(1.f-tRamp(v,.55f,.81f));
                    if(wt<=0)continue;
                    for(int o:{0,3,w*3,w*3+3}){
                        const float* p=scene+3*(size_t(iy)*w+ix)+o;
                        nr+=wt*std::max(0.f,p[0]);ng+=wt*std::max(0.f,p[1]);nb+=wt*std::max(0.f,p[2]);
                    }
                    ws+=wt;
                }
                float rg=nr/std::max(.0001f,ng),rb=nr/std::max(.0001f,nb);
                float radius=std::sqrt(mass*.31830989f)/rawScale;
                float skirtLight=halo/std::max(1.f,ns);
                // A strong red shoulder with little surrounding light already
                // gives a reliable line estimate. With diffuse incident light
                // use the occupancy-based bound instead, avoiding double count.
                float wing=tRamp(skirtLight,.014f,.023f);
                // Unclipped, partially filled pixels span a broad pedestal
                // when light is already distributed around the highlight.
                wing*=tRamp(ws/(rawScale*rawScale),.018f,.033f);
                spectral=tRamp(rg,1.43f,1.88f)*tRamp(rb,1.42f,2.01f)
                         *tRamp(ws,2.f,8.f)*tRamp(mass,1.05f,2.7f)
                         *(1.f-tRamp(radius,.078f,.114f))*(1.f-tRamp(area,.034f,.052f))
                         *(1.f-tRamp(rg,4.65f,5.75f)*(1.f-wing));
                // A fully white centre expands when clipped. De-weight
                // fully saturated sites when estimating the luminous extent.
                float effective=std::sqrt(std::max(0.f,mass-.80f*full)*.31830989f)/rawScale;
                // In a poorly resolved highlight the area of the non-clipped
                // shoulder is a second, less exposure-sensitive size estimate.
                float supportArea=ws/(rawScale*rawScale);
                // A saturated single band with no evidence in the other
                // wells is ambiguous (signs, reflected or painted surfaces).
                // Suppress the inferred excess when the blue signal vanishes.
                float allClipped=full/std::max(1.f,mass);
                float pure=tRamp(rb,5.8f,9.f)*(1.f-tRamp(allClipped,.01f,.20f))
                           *tRamp(supportArea,.016f,.024f);
                spectral*=(1.f-pure)*(1.f-tRamp(skirtLight,.044f,.065f))*(1.f-tRamp(power,.15f,.19f));
                // Detect compact broadband sources over a dark background.
                // Require clipping of several cells in *every* band, plus
                // evidence of red light in the unsaturated fringe.
                float redSupport=tRamp(rg,1.01f,1.35f)*tRamp(rb,.765f,1.020f);
                float broadGate=tRamp(allClipped,.36f,.56f)*tRamp(full,3.f,7.f)
                        *tRamp(radius,.050f,.065f)*(1.f-tRamp(radius,.081f,.111f))
                        *(1.f-tRamp(skirtLight,.014f,.037f))*(1.f-tRamp(rb,1.39f,1.90f))
                        *(1.f-tRamp(area,.034f,.052f))*(1.f-tRamp(power,.15f,.19f));
                float broadFlux=amount*unresolved*partial*rawScale*rawScale/std::max(1.f,mass)
                        *std::min(1.f,exposure/1.1f)*broadGate*redSupport;
                // Use integrated shoulder area to distinguish light already
                // spread by the lens from an unresolved bright core.
                if(broadFlux>0){
                    // Estimate nonuniform spill outside the central footprint.
                    // The fraction, not the sum, resists isolated hot sites.
                    float ambient=0,samples=0;
                    int ax=x+int(std::round(centerX/std::max(1.f,mass)));
                    int ay=y+int(std::round(centerY/std::max(1.f,mass)));
                    int radiusPx=std::max(2,int(std::ceil(.22f*rawScale)));
                    for(int j=std::max(0,ay-radiusPx);j<=std::min(nh-1,ay+radiusPx);j++)
                    for(int i=std::max(0,ax-radiusPx);i<=std::min(nw-1,ax+radiusPx);i++){
                        float r2=float((j-ay)*(j-ay)+(i-ax)*(i-ax))/(rawScale*rawScale);
                        if(r2<.0121f||r2>.0484f)continue;
                        float v;cell(i,j,v);
                        ambient+=tRamp(v,.004f,.013f);samples++;
                    }
                    float coverage=ambient/std::max(1.f,samples);
                    // A compact unsaturated fringe can still resolve a cone
                    // against an uneven but weak surround.
                    float warmCompact=tRamp(rg,1.36f,1.54f)*(1.f-tRamp(supportArea,.014f,.018f));
                    float fill=tRamp(coverage,.106f,.157f)*(1.f-warmCompact);
                    neutral=broadFlux*isolatedFraction(coverage);
                    cone=neutral*(1.f-fill);
                    // Weak red support in a cool clipped lamp does not
                    // justify a strong inner edge. Split the oblique path
                    // from the short one, which is constrained by colour.
                    cool=cone*(1.f-tRamp(rb,.85f,1.02f))
                        *tRamp(allClipped,.49f,.65f);
                }
                float size=.26f*tRamp(effective,.045f,.054f)
                          +.74f*tRamp(supportArea,.0101f,.0145f);
                float contrast=tRamp(skirtLight,.031f,.049f);
                size+=wing*(contrast-size);
                float weight=amount*spectral*partial*unresolved*rawScale*rawScale/std::max(1.f,mass);
                weight*=std::min(1.f,exposure/1.1f);
                // Saturation of every band is weaker evidence for an
                // additional line component than clipping in a single band.
                weight*=1.f-.115f*(1.f-wing)*size*tRamp(full/std::max(1.f,mass),.02f,.26f);
                coreDose=weight*redCore*(1+size*.52f)*(1-.74f*wing);
                rimDose=weight*(redRim+redScale*size)*(1-wing*(.18f+.26f*size));
                hazeDose=weight*redHaze*(1+size*.28f)*(1-wing*(.42f+.53f*size));
                // A small clipped area cannot support the same integrated
                // return as a resolved lamp. Below the reference size let
                // available near energy scale with illuminated area.
                float fullEvidence=tRamp(allClipped,.13f,.28f);
                float rich=tRamp(rg,1.78f,2.05f);
                float contrastEvidence=rich+(1.f-rich)*fullEvidence*tRamp(power,.041f,.065f);
                float sparse=1.f-tRamp(supportArea,.010f,.028f);
                float extent=tRamp(radius,.025f,.044f);
                float bound=std::min(1.f,radius*radius/(.028f*.028f));
                float weakSupport=tRamp(rg,1.9f,2.6f)*(1.f-fullEvidence);
                // On fine red filaments most signal sits in the unsaturated
                // shoulder. Preserve a bounded short-range contribution.
                float filament=weakSupport*tRamp(supportArea,.018f,.04f)
                              *(1.f-tRamp(radius,.024f,.042f));
                float separated=sparse+(1.f-sparse)*std::max(fullEvidence,extent*tRamp(power,.017f,.032f));
                float evidence=bound*std::max(separated,filament)*contrastEvidence;
                // When only one colour clips, the upper bound on the
                // transmitted energy is weak. Prefer the short return unless
                // the rest of the wells support a strong line source.
                float witness=tRamp(allClipped,.008f,.072f)*(1.f-tRamp(rb,3.65f,4.38f));
                float verified=fullEvidence+(1.f-fullEvidence)*witness;
                float clearWing=1.f-tRamp(supportArea,.018f,.035f);
                float saturatedRed=tRamp(rg,2.60f,3.60f)*fullEvidence;
                float path=verified*(clearWing+(1.f-clearWing)*saturatedRed);
                float smallFlux=tun("HR_MIN",.83f);
                float uncertain=tun("HR_WN",.69f);
                float nearWeight=uncertain+(1.f-uncertain)*verified;
                float farWeight=tun("HR_WR",.03f);
                float diffuse=tun("HR_WH",.16f);
                // For very small sources, allocate a capped share to the
                // short path. Never boost the long path with digital gain.
                float compactWeight=(1.f-verified)*(1.f-wing)*tRamp(rg,2.25f,2.55f)
                                   *(1.f-tRamp(rb,5.75f,8.f));
                float redOnly=1.f-verified;
                float spectralTail=tRamp(rb,5.f,10.f)*redOnly;
                float throughput=tRamp(1.6f-exposure,0.f,.72f);
                float singleBand=tRamp(rg,2.5f,3.2f)*tRamp(rb,8.f,19.f)*redOnly;
                nearWeight+=spectralTail*tun("HR_DN",.25f);
                diffuse+=spectralTail*tun("HR_DH",.07f);
                diffuse+=singleBand*tun("HR_SGLOW",2.f);
                smallFlux+=throughput*tun("HR_RECIP",2.90f);
                diffuse+=compactWeight*(.03f+throughput*tun("HR_TAIL",.24f));
                nearWeight+=compactWeight*smallFlux+filament*tun("HR_LUMEN",7.8f);
                float medium=1.f-clearWing;
                float mixed=medium*(1.f-saturatedRed);
                float scattered=std::max(0.f,1.f-path)*tRamp(radius,.037f,.051f)
                                  *mixed*(1.f-tRamp(skirtLight,.033f,.055f));
                hazeDose=evidence*(hazeDose*(diffuse+(1.f-diffuse)*verified)
                                 +scattered*rimDose*tun("HR_SCAT",.75f));
                coreDose*=nearWeight*evidence;
                rimDose*=evidence*(farWeight+(1.f-farWeight)*path+scattered*.26f);
            }

            if(clip<=0 && mix<=0 && coreDose+rimDose+hazeDose+neutral<=0)continue;
            float isolation=1.f-tRamp(area,.72f,.90f);
            // A linear strip fills more of the outer square than a compact
            // point of equal brightness. Use the ratio of the two moments
            // so a single window cannot act as a bank of point emitters.
            float sparse=(1.f-tRamp(area/(.001f+power),cover,cover+.11f))
                         *(1.f-tRamp(area,.20f,.30f));
            // Central second moments of well occupancy distinguish an
            // elongated light from a compact one. Use a round aperture and
            // the eigenvalue ratio to avoid favouring horizontal features.
            float skirt=0,anis=0;
            if(area<.32f){
                float m=0,xx=0,yy=0,xy=0,u=0,v=0;
                int walk=std::max(1,int(std::round(.047f*rawScale)));
                for(int j=-6;j<=6;j++)for(int i=-6;i<=6;i++){
                    if(i*i+j*j>36)continue;
                    int px=x+i*walk,py=y+j*walk;
                    if(px<0||py<0||px>=nw||py>=nh)continue;
                    float z;cell(px,py,z);
                    skirt+=tRamp(z,.09f,.15f)*(1.f-tRamp(z,.76f,.88f));
                    z*=z;
                    m+=z;u+=i*z;v+=j*z;xx+=i*i*z;yy+=j*j*z;xy+=i*j*z;
                }
                xx=xx*m-u*u;yy=yy*m-v*v;xy=xy*m-u*v;
                skirt/=113.f;
                anis=std::hypot(xx-yy,2*xy)/std::max(.001f,xx+yy);
                sparse*=1.f-tRamp(anis,.22f,.49f);
            }
            // Strong broad skirts are evidence of unresolved excess energy.
            // Hard-edged signs lack that evidence even if many sites clip.
            float robust=tRamp(power,.28f,.45f);
            float confidence=tRamp(skirt,.51f,.735f);
            float support=tRamp(skirt,.082f,.193f)*(1.f-tRamp(power,.31f,.44f)*(1.f-confidence));
            float lit=tRamp(power,.02f,.20f);
            float normal=std::min(1.35f,exposure/2.22f)*lit*isolation;
            float strip=tRamp(anis,.51f,.72f)*tRamp(power,.31f,.50f)
                       *(1.f-tRamp(area,.24f,.32f));
            float sheet=inter*(.12f+1.9f*power*power)*(1.f-sparse)
                       *(.06f+.94f*tRamp(area,.10f,.21f))*(1.f+2.6f*strip);
            // Bound the return of extended sources that are much larger
            // than the direct scatter footprint. Preserve some green flux.
            sheet*=std::min(1.f,.68f/std::max(.01f,normal))*(.66f+.34f*tRamp(area,.25f,.64f));
            float warm=sheet*normal*(.08f-.06f*strip);
            float broad=tRamp(power,.455f,.60f);
            float roll=1.f-(.25f+shoulder)*broad;
            // Split the compact scatter from the broader return of a
            // resolved, extended source. The illuminated shoulder is
            // informative even when the central sites are saturated.
            float focus=support*sparse*(1.f-robust)*tRamp(power,.06f,.16f);
            float tight=normal*smallNear*focus*(1.f+skirtGain*tRamp(skirt,.21f,.60f));
            float a=normal*(near0*robust*confidence*roll*sparse+sheet);
            float compactFar=weak*support*(1.f-.04f*tRamp(skirt,.3f,.57f)*(1.f-robust));
            float broadFar=wide*tRamp(power,.192f,.49f)*confidence*(1.f-farRollOff*broad);
            float b=normal*((compactFar+broadFar)*sparse+sheet*3.5f);
            // Censored RGB cores lose their spectral ratios. Infer a long-wave
            // source only when its unflooded skirt supplies positive evidence.
            float chroma=0,transmit=1,wideRed=0;
            // Beyond the unresolved-source regime the point-dose fit
            // would severely overstate the return of extended red signs.
            {
                bool unresolvedColour=area<.025f&&power<.085f;
                float rgb[3]={},count=0;
                int rad=std::max(2,int(std::round(.12f*rawScale)));
                int walk=std::max(1,rad/(unresolvedColour?5:3));
                rad=(rad/walk)*walk;
                for(int j=-rad;j<=rad;j+=walk)for(int i=-rad;i<=rad;i+=walk){
                    int px=x+i,py=y+j;
                    if(px<0||py<0||px>=nw||py>=nh)continue;
                    float v,cl=cell(px,py,v);
                    if(cl>.97f||v<.009f)continue;
                    int ix=int(sx(px)),iy=int(sy(py));
                    if(ix<0||ix+1>=w||iy<0||iy+1>=h)continue;
                    float weight=std::min(1.f,v/.06f);
                    for(int yy=0;yy<2;yy++)for(int xx=0;xx<2;xx++){
                        const float* color=scene+(size_t(iy+yy)*w+ix+xx)*3;
                        for(int c=0;c<3;c++)rgb[c]+=weight*std::max(0.f,color[c]);
                    }
                    count+=weight;
                }
                // The returned *red* exposure is poorly supported when
                // even the non-clipped shoulder is dominated by blue.
                float rb=rgb[0]/std::max(.001f,rgb[2]);
                float rg=rgb[0]/std::max(.001f,rgb[1]);
                float reliable=tRamp(count,3.f,10.f);
                float cold=1.f-tRamp(rb,.43f,.78f);
                float longWave=tRamp(std::min(rb,rg),1.1f,1.55f);
                // Clipped extended sources may have saturated blue after white
                // balance. Require green deficit and reject genuinely blue
                // shoulders instead of relying on the weakest colour ratio.
                float warmEdge=tRamp(rg,1.08f,1.35f)*tRamp(rb,.74f,1.17f);
                wideRed=reliable*warmEdge*tRamp(area,.22f,.36f)*(1.f-sparse);
                transmit+=reliable*(.55f*longWave*(1-sparse)-.95f*cold);
                if(unresolvedColour){
                    chroma=tRamp(std::min(rb,rg),1.55f,2.f)*tRamp(rg,1.9f,3.25f)
                          *reliable*(1.f-tRamp(power,.036f,.085f))*(1.f-tRamp(area,.009f,.025f));
                }
            }
            // Do not count every clipped window in a group as an
            // independent high-radiance lamp. Detect rising occupancy
            // beyond the direct footprint at fixed sensor distances.
            float surround=moment(x,y,outer),local=moment(x,y,middle);
            float crowd=tRamp(surround-local,0.f,.046f)*tRamp(surround,.04f,.10f);
            transmit*=1.f-(1.f-residual)*crowd;
            a*=transmit;b*=transmit;tight*=transmit;warm*=transmit;
            float line=chroma*std::min(exposure/.75f,1.05f)*tRamp(power,.004f,.033f);
            // A recovered short exposure constrains the excess. Where even
            // that exposure clips, smoothly defer to the bounded prior.
            float missing=tRamp(lower/ceiling,.95f,.99f);
            if(l.haloShort && ceiling>1.f){
                float evidence=l.haloShort[size_t(y)*nw+x]/255.f;
                // A residual of one CFA cell is enough to displace an entire
                // tiny beacon. Allow a neighbourhood only for unresolved
                // long-wave sources. Require clipping in the base as well.
                if(chroma>0 && evidence<1.f){
                    float nearby=0;
                    for(int j=std::max(0,y-1);j<=std::min(nh-1,y+1);++j)
                        for(int i=std::max(0,x-1);i<=std::min(nw-1,x+1);++i)
                            nearby=std::max(nearby,l.haloShort[size_t(j)*nw+i]/255.f);
                    evidence+=chroma*(nearby-evidence);
                }
                missing=std::max(missing,clip*evidence);
            }
            // The PSF of an unresolved emitter carries a fixed incident
            // flux. Magnifying the clipped sensor patch does not give
            // four independent observations of that flux.
            line*=unresolved;
            tight*=unresolved;
            float dose=(a+b+tight)*(1-chroma)+(redNear+redFar)*line;
            // In a deep bracket the preserved measurements are already
            // scattered by returnLight(). Only the remaining censored
            // fraction warrants an additional estimate in that case.
            float observed=l.haloPeaks?0.f:std::min(1.f,.08f*exposure*std::max(0.f,lower-1.f)/std::max(1e-6f,dose));
            // Crossfade the estimates before nonlinear development.
            neutral*=1-mix;cone*=1-mix;
            coreDose*=1-mix;rimDose*=1-mix;hazeDose*=1-mix;
            float gate=(1-mix)*amount*(missing+(clip-missing)*observed)*(1.f-spectral);
            a*=gate*(1-chroma);
            b*=gate*(1-chroma);
            tight*=gate*(1-chroma);
            if(mix<=0 && coreDose+rimDose+hazeDose+neutral+a+b+tight+(redNear+redFar)*line*gate<.00001f)continue;
            // Estimate the centroid of unresolved narrowband emitters.
            // Two-fold digital enlargement also magnifies the saturation
            // footprint. Subtract that spurious spread in source space,
            // leaving the support PSF fixed in mm. Splat at subcell precision.
            float dx=0,dy=0;
            if(zoom==2 && line>0){
                float m=0;
                int radius=std::max(1,int(std::round(.14f*rawScale)));
                for(int j=-radius;j<=radius;j++)for(int i=-radius;i<=radius;i++){
                    if(i*i+j*j>radius*radius)continue;
                    int px=x+i,py=y+j;
                    if(px<0||py<0||px>=nw||py>=nh)continue;
                    float v,d=tRamp(cell(px,py,v),.95f,.99f);
                    dx+=i*d;dy+=j*d;m+=d;
                }
                // Four projected pixels per cell. For a wholly unresolved
                // emitter, shrink offsets from the centroid to half-size.
                float shift=chroma*2.f/std::max(.01f,m);
                dx*=shift;dy*=shift;
            }
            auto deposit=[&](int i,int j,float weight){
                if(weight<=0||i<0||j<0||i>=sw||j>=sh)return;
                auto& row=bins[j];
                if(latest[i]!=j){
                    index[i]=int(row.size());latest[i]=j;
                    row.push_back({});row.back().x=i;
                }
                auto& c=row[index[i]];
                // Compact broadband sources with a weak shoulder retain some
                // short-wave scatter. For large emitters keep the oblique
                // portion of the red dose separately for interlayer coupling.
                if(mix>0){
                    c.multi=true;
                    for(int h=0;h<10;h++)c.returned[h]+=fitted[h]*weight;
                }
                c.cool+=cool*(1-mix)*weight;
                c.neutral+=neutral*weight;c.cone+=cone*weight;
                c.core+=coreDose*weight;c.rim+=rimDose*weight;c.haze+=hazeDose*weight;
                c.shortB+=normal*focus*gate*weight*(1-chroma)*shortB*unresolved*transmit*(1.f-tRamp(skirt,.23f,.57f));
                c.broadR+=broad*b*weight*sparse;
                c.resolvedR+=robust*b*weight*sparse*(1.f-broad);
                // A longer diffuse path only for spatially extended lights
                // supported by a non-clipped, long-wavelength shoulder.
                c.extR+=std::min(b*veilShare,6.f*gate*normal)*weight*wideRed;
                c.tightR+=tight*weight;
                c.line+=line*gate*weight;
                // Bounded first-order change in the spectral mixture with
                // local well occupancy. Weight by unresolved flux before binning.
                // Even at -0.30 the near green coefficient remains positive.
                float tint=std::clamp((.03f-power)*50.f,-.30f,.30f);
                c.lineTint+=line*gate*weight*tint;
                c.causticR+=line*gate*weight*std::clamp(saturation-selectivity*tint,0.f,.35f);
                c.nearR+=a*weight;c.farR+=b*weight;
                c.nearG+=(greenNear*line+warm*(1-chroma))*gate*weight;
                c.farG+=(greenFar*line+warm*3.5f*(1-chroma))*gate*weight;
                any=true;
            };
            if(dx==0 && dy==0)deposit(int(cx)/step,int(cy)/step,cellArea);
            else{
                float u=(cx+dx+.5f)/step-.5f,v=(cy+dy+.5f)/step-.5f;
                int x0=int(std::floor(u)),y0=int(std::floor(v));u-=x0;v-=y0;
                deposit(x0,y0,cellArea*(1-u)*(1-v));
                deposit(x0+1,y0,cellArea*u*(1-v));
                deposit(x0,y0+1,cellArea*(1-u)*v);
                deposit(x0+1,y0+1,cellArea*u*v);
            }
        }
        std::vector<double>().swap(integral);
        if(!any)return;
        float scale=ppm/step;
        int rad=std::max(2,int(std::ceil(.86f*scale)));
        auto psf=kernel(scale,rad);
        map.resize(size_t(sw)*sh);
        // Each worker owns its output rows. Accumulation order is fixed.
        parallelFor(sh,[&](int y){
            Beam* dst=map.data()+size_t(y)*sw;
            for(int v=std::max(0,y-rad);v<=std::min(sh-1,y+rad);v++){
                const auto* kernelRow=&psf[(y-v+rad)*(rad*2+1)];
                for(const auto& c:bins[v]){
                    int from=std::max(0,c.x-rad),to=std::min(sw,c.x+rad+1);
                    for(int u=from;u<to;u++){
                        const auto& m=kernelRow[u-c.x+rad];
                        dst[u].r+=m.nearR*c.nearR+m.tir*(c.farR-c.resolvedR)+m.diffuse*c.extR
                                 +m.resolved*c.resolvedR+m.tight*c.tightR;

                        if(c.multi){
                            for(int h=0;h<5;h++){
                                dst[u].r+=c.returned[h]*m.basis[h];
                                dst[u].g+=c.returned[h+5]*m.basis[h];
                            }
                        }
                        if(c.neutral>0){
                            // A continuous high shoulder broadens the return.
                            float pedestal=std::max(0.f,c.neutral-c.cone);
                            dst[u].r+=c.cone*(nCore*m.lineNear+nBase*(m.tir*(1.f-nMix)+m.nearG*nMix))
                                    +pedestal*(.22f*m.nearG+.19f*m.tir+.195f*m.second)
                                    +nFar*c.cone*((1.f-nDiff)*m.second+nDiff*m.diffuse);
                            dst[u].r+=c.cool*(nFar*(1.4f*m.second+.26f*m.diffuse)
                                          +nBase*(.5f*m.tir+coolBase*m.nearG)-.91f*nCore*m.lineNear);
                            dst[u].g+=coolGreen*c.cool*m.nearR+nGreen*c.cone*m.nearR+.054f*pedestal*m.nearR;
                        }
                        if(c.core>0 || c.rim>0 || c.haze>0){
                            dst[u].r+=c.core*m.lineNear+c.haze*m.nearG
                                    +c.rim*(m.resolved*selective+m.tir*(1.f-selective));
                            dst[u].g+=coreGreen*c.core*m.tight+rimGreen*c.rim*m.tir;
                        }
                        dst[u].oblique+=m.tir*c.broadR;
                        dst[u].b+=((1-skirtReturn)*m.nearG+skirtReturn*m.tir)*c.shortB;
                        if(c.line>0){
                            dst[u].line+=m.tight*c.line;
                            dst[u].r+=redNear*m.lineNear*c.line
                                     +redFar*(m.lineTir*(c.line-c.causticR)+m.caustic*c.causticR);
                            dst[u].g+=coreG*(m.nearR*(1-focusG)+m.tight*focusG)*(c.line+tintG*c.lineTint)
                                       +greenTilt*c.lineTint*(greenNear*m.nearG+.55f*greenFar*m.tir);
                        }
                        dst[u].g+=m.nearG*c.nearG+m.tir*(c.farG+veilG*c.extR);
                    }
                }
            }
        });
    }
    Beam at(int x,int y)const{
        float a=std::clamp((x+.5f)/step-.5f,0.f,float(sw-1));
        float b=std::clamp((y+.5f)/step-.5f,0.f,float(sh-1));
        int i=int(a),j=int(b),u=std::min(i+1,sw-1),v=std::min(j+1,sh-1);
        float fx=a-i,fy=b-j;
        const auto* top=map.data()+size_t(j)*sw;
        const auto* bottom=map.data()+size_t(v)*sw;
        auto blend=[&](float Beam::*m){
            return ((1-fx)*(top[i].*m)+fx*(top[u].*m))*(1-fy)
                +((1-fx)*(bottom[i].*m)+fx*(bottom[u].*m))*fy;
        };
        return {blend(&Beam::r),blend(&Beam::g),blend(&Beam::line),blend(&Beam::b),blend(&Beam::oblique)};
    }
};
}
