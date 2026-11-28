// Fast rollout for the calibrated area-weighted pad model. All lengths are metres.
#include <algorithm>
#include <cmath>
#include <vector>
using std::max;
using std::min;
struct Vec {
    double x,y,z;
    Vec operator+(Vec b) const{return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const{return {x-b.x,y-b.y,z-b.z};}
    Vec operator*(double f) const{return {x*f,y*f,z*f};}
    double dot(Vec b) const{return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b) const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double norm() const{return std::sqrt(dot(*this));}
};
static Vec rot(Vec v,Vec n,double co,double si){return v*co+n.cross(v)*si+n*(n.dot(v)*(1-co));}
extern "C" double rollout(int nf,int nv,const Vec* p,const Vec* axis,const Vec* center,double radius,
    const double* grid,const int* dims,const double* low,const double* dx,const double* area,const int* digit,
    double friction,double* history,int* contacts){
    const double dt=1./300.,I=max(.000003,.055*radius*radius*.65);
    const Vec n=*axis,c=*center;
    std::vector<Vec> elastic(nv);std::vector<char> was(nv);
    double angle=0,omega=0,peak=0;history[0]=0;
    for(int frame=1;frame<nf;frame++){
        bool hit=false;
        for(int step=1;step<=10;step++){
            double co=std::cos(angle),si=std::sin(angle),loads[5]={},torques[5]={};
            for(int i=0;i<nv;i++){
                const Vec from=p[(frame-1)*nv+i],vel=(p[frame*nv+i]-from)*30;
                const Vec r=from+vel*(dt*step)-c,local=rot(r,n,co,-si)+c;
                double coord[3]={local.x,local.y,local.z},u[3];int ix[3];bool valid=true;
                for(int j=0;j<3;j++){
                    double v=(coord[j]-low[j])/dx[j];if(!(v>=0&&v<=dims[j]-1)){valid=false;break;}
                    ix[j]=min(int(v),dims[j]-2);u[j]=v-ix[j];
                }
                if(!valid){was[i]=0;continue;}
                double q[4]={};
                for(int x=0;x<2;x++)for(int y=0;y<2;y++)for(int z=0;z<2;z++){
                    const double w=(x?u[0]:1-u[0])*(y?u[1]:1-u[1])*(z?u[2]:1-u[2]);
                    const double* data=grid+4*(((ix[0]+x)*dims[1]+ix[1]+y)*dims[2]+ix[2]+z);
                    for(int j=0;j<4;j++)q[j]+=w*data[j];
                }
                if(!(q[0]<.0012)){was[i]=0;continue;}
                Vec norm={q[1],q[2],q[3]};double mag=norm.norm();
                if(mag<1.e-10){was[i]=0;continue;}
                norm=rot(norm*(1./mag),n,co,si);
                Vec v=vel-n.cross(r)*omega;double vn=v.dot(norm);Vec vt=v-norm*vn;
                double a=area[i],force=std::clamp(a*4e7*std::clamp(.0012-q[0],0.,.006)-a*4e4*vn,0.,3.3);
                Vec strain=(was[i]?elastic[i]:Vec{})+vt*dt;strain=strain-norm*strain.dot(norm);
                Vec ft=strain*(a*9e6)+vt*(a*1e4);ft=ft*min(1.,friction*force/max(1.e-10,ft.norm()));
                elastic[i]=(ft-vt*(a*1e4))*(1./(a*9e6));was[i]=1;hit=true;
                loads[digit[i]]+=force;torques[digit[i]]+=r.cross(ft-norm*force).dot(n);
            }
            double torque=0;
            for(int j=0;j<5;j++){torque+=torques[j]*min(1.,4./max(1.e-10,loads[j]));peak=max(peak,min(4.,loads[j]));}
            double om=(I*omega+dt*torque)/(I+.0015*dt);omega=std::copysign(max(0.,std::abs(om)-.006*dt/(I+.0015*dt)),om);angle+=omega*dt;
        }
        history[frame]=angle;contacts[frame-1]=int(hit);
    }
    return peak;
}
