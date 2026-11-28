#include <algorithm>
#include <cmath>
#include <cstddef>
static double surface(const double *field, int nr, int nz, double r, double z) {
    if (!(r>=0 && z>=0 && r<nr-1 && z<nz-1)) return NAN;
    int i=(int)r, j=(int)z; double a=r-i, b=z-j;
    const double *row=field+i*nz+j;
    return (1-a)*((1-b)*row[0]+b*row[1])+a*((1-b)*row[nz]+b*row[nz+1]);
}
extern "C" void hinge(const double *xyz,int n,int fingers,int points,const double *s0,const double *s1,int nr,int nz,
                      const double *grid,double width,double mass,double brake,double *hist,double *touch,double *max_tau) {
    double angle=0,rate=0,dt=1.0/360; hist[0]=0; *max_tau=0;
    int stride=3*fingers*points; double inertia=mass*width*width/3;
    for(int i=1;i<n;i++){
        bool hit=false;
        for(int h=1;h<=12;h++){
            double t=h/12.0, cs=cos(angle),sn=sin(angle),tau=0;
            for(int d=0;d<fingers;d++){
                double strength=0,torque=0;
                for(int j=0;j<points;j++){
                    const double *p=xyz+(i-1)*stride+3*(d*points+j);
                    double u=p[0]+t*(p[stride]-p[0]),v=p[1]+t*(p[stride+1]-p[1]),z=p[2]+t*(p[stride+2]-p[2]);
                    double x=u*cs+v*sn,y=-u*sn+v*cs, gx=(x-grid[0])*grid[2],gz=(z-grid[1])*grid[3];
                    double front=y-surface(s0,nr,nz,gx,gz),back=surface(s1,nr,nz,gx,gz)-y;
                    bool pos=front<=back;double gap=pos?front:back;
                    if(gap>-.0012 && gap<.008){double f=(gap+.0012)*320;strength+=f;torque+=(pos?1.:-1.)*x*f;}
                }
                tau+=torque*std::min(1.,4./std::max(1.e-9,strength));
            }
            *max_tau=std::max(*max_tau,fabs(tau));hit|=fabs(tau)>.002;
            rate+=(tau-.026*rate)*dt/inertia; rate=copysign(std::max(0.,fabs(rate)-brake*dt/inertia),rate);angle+=rate*dt;
        }
        hist[i]=angle;touch[i-1]=hit;
    }
}
