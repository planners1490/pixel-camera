#include "../app/src/main/cpp/grain_core.cpp"
#include <cassert>
using namespace gc;
int main(){
    for(int i=0;i<4;i++){
        double ss=0;
        for(int k=0;k<24;k++){
            int t,l,id;
            float p[3],expected[3];
            assert(scanf("%d%d%d%f%f%f%f%f%f",&t,&l,&id,p,p+1,p+2,expected,expected+1,expected+2)==9);
            const auto& film=printer(t);
            film.expose(p);
            for(int c=0;c<3;c++){
                double err=std::log2(p[c]/expected[c]);
                ss+=err*err;
            }
            for(auto& x:p) x*=film.reference;
            logExposure(p,t);
            for(int c=0;c<3;c++) p[c]=film.amount(c,p[c]);
            film.neg(p); film.positive(p);
            printf("%d %d %d %.8f %.8f %.8f\n",t,l,id,p[0],p[1],p[2]);
        }
        fprintf(stderr,"%s %s RMS layer error (stops) %.5f\n",i<2?"Grain":"Tungsten",i%2?"3200K":"D65",sqrt(ss/72));
    }
}
