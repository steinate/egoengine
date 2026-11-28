// Perspective-correct depth test at the pixel centres of the recorded 640 x 360 camera.
#include <algorithm>
#include <cmath>
#include <cstdint>
struct Point { double x,y,z; };
static constexpr int W=640, H=360;
static constexpr double NEAR=.015;
static Point cut(Point a,Point b) {
    const double t=(NEAR-a.z)/(b.z-a.z);
    return {a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),NEAR};
}
static void triangle(Point a,Point b,Point c,const double *k,uint8_t tag,
                     float *depth,uint8_t *ids,float *hand) {
    auto project=[k](Point p){return Point{k[0]*p.x/p.z+k[2],k[1]*p.y/p.z+k[3],1/p.z};};
    a=project(a);b=project(b);c=project(c);
    const double bx=b.x-a.x,by=b.y-a.y,cx=c.x-a.x,cy=c.y-a.y;
    const double det=bx*cy-by*cx;
    if(std::abs(det)<1e-9)return;
    const int x0=std::max(0,int(ceil(std::min({a.x,b.x,c.x})-.5)));
    const int x1=std::min(W-1,int(floor(std::max({a.x,b.x,c.x})-.5)));
    const int y0=std::max(0,int(ceil(std::min({a.y,b.y,c.y})-.5)));
    const int y1=std::min(H-1,int(floor(std::max({a.y,b.y,c.y})-.5)));
    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x) {
        const double dx=x+.5-a.x,dy=y+.5-a.y;
        const double u=(dx*cy-dy*cx)/det,v=(bx*dy-by*dx)/det;
        if(u<0||v<0||u+v>1)continue;
        const float inv=a.z+u*(b.z-a.z)+v*(c.z-a.z);
        const int i=W*y+x;
        if((tag==1 || tag==7 || tag==8) && inv>hand[i])hand[i]=inv;
        if(inv>depth[i]){depth[i]=inv;ids[i]=tag;}
    }
}
extern "C" void draw(const double *xyz,const int32_t *indices,const uint8_t *tags,int count,
                     const double *k,float *depth,uint8_t *ids,float *hand) {
    for(int i=0;i<count;++i) {
        Point input[3],clipped[4];int n=0;
        for(int j=0;j<3;++j){const double *p=xyz+3*indices[3*i+j];input[j]={p[0],p[1],p[2]};}
        for(int j=0;j<3;++j){const Point a=input[j],b=input[(j+1)%3];if(a.z>=NEAR)clipped[n++]=a;
            if((a.z>=NEAR)!=(b.z>=NEAR))clipped[n++]=cut(a,b);}
        for(int j=2;j<n;++j)triangle(clipped[0],clipped[j-1],clipped[j],k,tags[i],depth,ids,hand);
    }
}
