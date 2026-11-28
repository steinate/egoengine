// Clip each rendered triangle to the actual tabletop footprint and calibrated optical frustum.
#include <algorithm>
#include <cmath>
struct P { double x,y,z; };
static int cut(P* p,int n,const double* a) {
    P q[64];int count=0;auto val=[&](P v){return a[0]*v.x+a[1]*v.y+a[2]*v.z+a[3];};
    for(int i=0;i<n;++i){P v=p[i],w=p[(i+1)%n];double d=val(v),e=val(w);
        if(d>=0)q[count++]=v;
        if((d<0&&e>0)||(d>0&&e<0)){double t=d/(d-e);q[count++]={v.x+t*(w.x-v.x),v.y+t*(w.y-v.y),v.z+t*(w.z-v.z)};}
    }
    std::copy(q,q+count,p);return count;
}
extern "C" void check(const P* pts,const P* cam,int nf,const int* faces,const int* side,const int* kind,
 const double* tab,int nt,double top,const double* screen,double* out) {
    // Per side: lowest clearance within the footprint, closest visible z by mesh class, and all-visible z.
    for(int f=0;f<nf;++f){
        auto id=faces+3*f;double* r=out+side[f]*5;
        if(std::min({pts[id[0]].z,pts[id[1]].z,pts[id[2]].z})<top+r[0]){
            P p[64]={pts[id[0]],pts[id[1]],pts[id[2]]};int n=3;
            for(int a=0;a<nt&&n;a++)n=cut(p,n,tab+a*4);
            for(int a=0;a<n;a++)r[0]=std::min(r[0],p[a].z-top);
        }
        int k=1+kind[f];
        if(std::min({cam[id[0]].z,cam[id[1]].z,cam[id[2]].z})<r[k]){
            P p[64]={cam[id[0]],cam[id[1]],cam[id[2]]};int n=3;
            for(int a=0;a<5&&n;a++)n=cut(p,n,screen+a*4);
            for(int a=0;a<n;a++)r[k]=std::min(r[k],p[a].z);
        }
    }
}
