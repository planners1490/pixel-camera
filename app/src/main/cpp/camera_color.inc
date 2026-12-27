// Camera2 SENSOR_COLOR_TRANSFORM maps XYZ to reference (golden) camera,
// SENSOR_CALIBRATION_TRANSFORM maps reference to device. A fixed film must
// retain colour casts under other lights. Invert at the stock's reference,
// never at the scene AWB estimate. The HAL transform remains the fallback.
namespace {
using Matrix3 = std::array<double,9>;

Matrix3 product3(const Matrix3& a,const Matrix3& b) {
    Matrix3 r{};
    for(int y=0;y<3;y++) for(int x=0;x<3;x++) for(int i=0;i<3;i++)
        r[3*y+x]+=a[3*y+i]*b[3*i+x];
    return r;
}
int referenceKelvin(int exif) {
    switch(exif) {
        case 17:return 2856;   // Standard A
        case 18:return 4874;   // Standard B
        case 19:return 6774;   // Standard C
        case 20:return 5503;   // D55
        case 21:return 6504;   // D65
        case 22:return 7504;   // D75
        case 23:return 5003;   // D50
        default:return 0;      // avoid guessing the SPD of an arbitrary source
    }
}
bool invert3(const Matrix3& m,Matrix3& r) {
    for(int i=0;i<3;i++) for(int j=0;j<3;j++) {
        int a=3*((j+1)%3),b=3*((j+2)%3),u=(i+1)%3,v=(i+2)%3;
        r[3*i+j]=m[a+u]*m[b+v]-m[a+v]*m[b+u];
    }
    double det=m[0]*r[0]+m[1]*r[3]+m[2]*r[6];
    if(!(det>1.e-5))return false;
    double n=0,inv=0;
    for(size_t i=0;i<9;i++) {
        r[i]/=det;
        n+=m[i]*m[i];inv+=r[i]*r[i];
    }
    return n*inv<1600; // Frobenius condition, reject ill-conditioned metadata
}
}

bool fixedFilmColor(bool tungsten,int ill1,int ill2,const float* matrices,
                    float* wb,float* ccm) {
    // Two sets, each with XYZ -> reference camera followed by the individual
    // device calibration. Interpolate both separately in reciprocal kelvin.
    int t1=referenceKelvin(ill1),t2=referenceKelvin(ill2);
    if(!t1||!t2||t1==t2)return false;
    double target=tungsten?3200.:6504.;
    double u=(1/target-1./t1)/(1./t2-1./t1);
    if(u<-.05||u>1.05)return false;
    u=std::clamp(u,0.,1.);
    Matrix3 color{},calibration{};
    for(int i=0;i<18;i++) {
        double a=matrices[i],b=matrices[18+i];
        if(!(std::abs(a)<12&&std::abs(b)<12))return false;
        (i<9?color:calibration)[i%9]=a+u*(b-a);
    }
    // Some synthetic cameras supply an identity matrix in lieu of a profile.
    double off=0;
    for(int i=0;i<9;i++)if(i%4)off+=std::abs(color[i]);
    if(off<.01)return false;
    Matrix3 cam=product3(calibration,color),inv{};
    if(!invert3(cam,inv))return false;
    // Same observer, integration interval (380..780 nm) and SPD as spectra.py.
    const double X=tungsten?1.06116513773:.95042966940;
    const double Z=tungsten?.44534741434:1.08880054703;
    double white[3];
    for(int i=0;i<3;i++) {
        white[i]=X*cam[3*i]+cam[3*i+1]+Z*cam[3*i+2];
        if(!(white[i]>.005&&white[i]<8))return false;
    }
    const Matrix3 xyzTo2020={1.716651188,-.355670784,-.253366281,
        -.666684352,1.616481237,.015768546,.017639857,-.042770613,.942103121};
    const Matrix3 to709={1.660491002,-.587641139,-.072849863,
        -.124550475,1.132899897,-.008349423,-.018150763,-.100578898,1.118729661};
    auto m=product3(xyzTo2020,inv);
    for(int i=0;i<3;i++) {
        // The spectral prior uses radiance divided by the stock white's
        // response in each Rec.2020 primary, not a D50 display adaptation.
        double s=0;
        for(int j=0;j<3;j++)s+=(m[3*i+j]*=white[j]);
        if(!(s>.05))return false;
        for(int j=0;j<3;j++)m[3*i+j]/=s;
    }
    m=product3(to709,m);
    for(double v:m)if(!(std::abs(v)<9))return false;
    double r=white[1]/white[0],b=white[1]/white[2];
    if(!(r>.2&&r<8&&b>.2&&b<8))return false;
    // Keep only the per-row green correction from the capture metadata.
    float green=wb[1]+wb[2];
    float even=green>0?2*wb[1]/green:1;
    if(!(even>.8f&&even<1.2f))even=1;
    wb[0]=float(r);wb[1]=even;wb[2]=2-even;wb[3]=float(b);
    std::copy(m.begin(),m.end(),ccm);
    return true;
}
