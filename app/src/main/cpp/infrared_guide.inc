// Combine the measured RGB/NIR colour prior with the neural estimate on the
// same exposure scale. The residual, not the whole image, is interpolated.
// All coordinates refer to the raw crop, before the display rotation.
struct IrSample {
    float Y,logY,prior;
    bool neutral;
};
IrSample irSample(const float* p,float exposure){
    float r=std::max(1.660491f*p[0]-.587641f*p[1]-.072850f*p[2],0.f);
    float g=std::max(-.124550f*p[0]+1.132900f*p[1]-.008349f*p[2],0.f);
    float b=std::max(-.018151f*p[0]-.100579f*p[1]+1.118730f*p[2],0.f);
    float Y=.2126f*r+.7152f*g+.0722f*b;
    float mx=std::max(r,std::max(g,b)),mn=std::min(r,std::min(g,b));
    bool gray=mx-mn<.12f*mx && Y*exposure>.05f && Y*exposure<.7f;
    return {Y,std::log2(std::max(Y*exposure,.002f)),nirStops(r*exposure,g*exposure,b*exposure),gray};
}

struct IrGuide {
    struct Cell {float luma,prior,delta;};
    int mw,mh;
    float sx,sy;
    std::vector<Cell> cells;
    static float similarity(float Y,float p,const Cell& c){
        float d=(Y-c.luma)/.58f, e=(p-c.prior)/.52f;
        return 1/(1+d*d+e*e);
    }
    IrGuide(const std::vector<float>& rgb,int w,int h,const Look& look):
        mw(look.nirW),mh(look.nirH),sx(float(mw)/w),sy(float(mh)/h){
        if(!look.nirMap||mw<2||mh<2) return;
        std::vector<IrSample> samples((size_t)mw*mh);
        cells.resize(samples.size());
        std::vector<Cell> raw(samples.size());
        // Average linear sensor samples *within* each cell. Iterating by cell
        // also covers small inputs with no gaps in odd rows and columns.
        parallelFor(mh,[&](int y){
            const int top=y*h/mh, bottom=std::max(top+1,(y+1)*h/mh);
            for(int x=0;x<mw;x++){
                const int left=x*w/mw,right=std::max(left+1,(x+1)*w/mw);
                float p[3]={};
                for(int j=top;j<bottom;j++) for(int i=left;i<right;i++){
                    const float* pixel=&rgb[3*((size_t)j*w+i)];
                    for(int c=0;c<3;c++)p[c]+=pixel[c];
                }
                for(float& v:p)v/=(bottom-top)*(right-left);
                size_t index=(size_t)y*mw+x;
                IrSample a=irSample(p,look.nirExposure);
                samples[index]=a;
                raw[index]={a.logY,a.prior,std::clamp(look.nirMap[index],-4.f,4.f)-a.prior};
            }
        });
        constexpr float sigma=.82f;
        const float weights[]={1.f,std::exp(-.5f/(sigma*sigma)),std::exp(-2.f/(sigma*sigma))};
        parallelFor(mh,[&](int y){
            for(int x=0;x<mw;x++){
                size_t index=(size_t)y*mw+x;
                Cell a=raw[index];
                float sum=0,norm=0;
                for(int j=-2;j<=2;j++)for(int i=-2;i<=2;i++){
                    const Cell& b=raw[(size_t)std::clamp(y+j,0,mh-1)*mw+std::clamp(x+i,0,mw-1)];
                    float weight=weights[std::abs(j)]*weights[std::abs(i)]*similarity(a.luma,a.prior,b);
                    sum+=weight*b.delta; norm+=weight;
                }
                cells[index]={a.luma,a.prior,.86f*sum/norm};
            }
        });
        // The training target ties the two exposures on neutral pixels.
        // Shrink that offset; a grey visible surface need not be NIR neutral.
        std::vector<float> offsets;
        for(size_t i=0;i<cells.size();i++)
            if(samples[i].neutral) offsets.push_back(cells[i].prior+cells[i].delta);
        if(offsets.size()>=std::max<size_t>(32,cells.size()/320)){
            auto mid=offsets.begin()+offsets.size()/2;
            std::nth_element(offsets.begin(),mid,offsets.end());
            float correction=.5f*std::clamp(*mid,-1.f,1.f);
            for(Cell& c:cells)c.delta-=correction;
        }
        // Bounded residual regression from the EPFL training split.
        // Use a half step for transfer to other camera pipelines. Operate on
        // the low-resolution guide and preserve detail in the native prior.
        parallelFor(mh,[&](int y){
            for(int x=0;x<mw;x++){
                Cell& c=cells[(size_t)y*mw+x];
                float near=0;
                for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
                    const auto& n=raw[(size_t)std::clamp(y+dy,0,mh-1)*mw+std::clamp(x+dx,0,mw-1)];
                    near+=n.luma*((dx==0?2:1)*(dy==0?2:1))*.0625f;
                }
                const float pred=c.prior+c.delta;
                const float h=(c.luma+2.5f)*.4f;
                float dv=.097f*pred+.089f*c.prior-.027f*pred*std::abs(pred)
                        -.046f*h*pred-.109f*(c.luma-near);
                c.delta+=.5f*std::clamp(dv,-.45f,.45f);
            }
        });
    }
    float stops(int x,int y,const IrSample& s)const{
        if(cells.empty()) return s.prior;
        float xx=std::clamp((x+.5f)*sx-.5f,0.f,float(mw-1));
        float yy=std::clamp((y+.5f)*sy-.5f,0.f,float(mh-1));
        int i=std::min(int(xx),mw-2),j=std::min(int(yy),mh-2);
        float u=xx-i,v=yy-j;
        const Cell* p=&cells[(size_t)j*mw+i];
        float sum=0,wt=0;
        auto add=[&](const Cell& c,float area){
            float a=area*similarity(s.logY,s.prior,c);
            sum+=a*c.delta;wt+=a;
        };
        add(p[0],(1-u)*(1-v));add(p[1],u*(1-v));
        add(p[mw],(1-u)*v);add(p[mw+1],u*v);
        return std::clamp(s.prior+sum/std::max(1e-6f,wt),-4.f,4.f);
    }
};
