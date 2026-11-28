#include <algorithm>
#include <cmath>
#include "hinge_rollout.cc"

// Torque as a function of the difference between the door and hand angles.
extern "C" void patch_map(const double* prev,const double* next,int n,int points,
                          const double* field0,const double* field1,int nr,int nz,
                          const double* grid,const double* angles,int count,double* out) {
    for(int h=0;h<12;++h) for(int a=0;a<count;++a){
        double angle=angles[a],u=(h+1)/12.,cs=cos(angle),sn=sin(angle),total=0;
        for(int finger=0;finger<n;++finger){
            double force=0,torque=0;
            for(int j=0;j<points;++j){
                int q=3*(finger*points+j);
                double wx=prev[q]+u*(next[q]-prev[q]),wy=prev[q+1]+u*(next[q+1]-prev[q+1]);
                double z=prev[q+2]+u*(next[q+2]-prev[q+2]);
                double x=wx*cs+wy*sn,y=-wx*sn+wy*cs;
                double r=(x-grid[0])*grid[2],iz=(z-grid[1])*grid[3];
                double front=y-surface(field0,nr,nz,r,iz),back=surface(field1,nr,nz,r,iz)-y;
                bool pos=front<=back;double gap=pos?front:back;
                if(gap>-.0012 && gap<.008){double f=(gap+.0012)*320;force+=f;torque+=(pos?1:-1)*x*f;}
            }
            total+=torque*std::min(1.,4./std::max(1.e-9,force));
        }
        out[h*count+a]=total;
    }
}
