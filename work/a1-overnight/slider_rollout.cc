#include <algorithm>
#include <cmath>
extern "C" void slide(const double* base,const double* disp,int n,int fingers,int pads,double brake,double* hist,double* hit){
 double speed=0,x=0;hist[0]=0;double dt=1./480;
 for(int f=1;f<n;f++){
    bool contact=false;
    for(int h=1;h<=16;h++){
      double alpha=h/16.,offset=disp[f-1]+alpha*(disp[f]-disp[f-1])-x,F=0;
      for(int i=0;i<fingers;i++){
        double total=0;const double *p=base+((f-1)*fingers+i)*pads;
        for(int j=0;j<pads;j++){double d=p[j]+alpha*(p[fingers*pads+j]-p[j])+offset;if(d>=-.0012 && d<.009) total+=d+.0012;}
        F+=std::min(3.,285*total);
      }
      contact|=F>.05;speed+=(F-5.5*speed)*dt/.6;speed=std::max(0.,speed-brake*dt/.6);x+=speed*dt;
    }
    hist[f]=x;hit[f-1]=contact;
 }
}
