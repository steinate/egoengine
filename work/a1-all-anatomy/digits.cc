// Check all ten inter-digit pairs on the posed Worker surface. Bounds are refit each frame.
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
using V=std::array<double,3>;
using Tri=std::array<int,3>;
V sub(V a,V b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
V cross(V a,V b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
bool edge(V a,V b,Tri t,const V*p){
 V e=sub(b,a),u=sub(p[t[1]],p[t[0]]),v=sub(p[t[2]],p[t[0]]),n=cross(e,v);
 double det=dot(u,n);if(std::abs(det)<1e-12)return false;
 V q=sub(a,p[t[0]]);double beta=dot(q,n)/det;if(beta<0||beta>1)return false;
 V w=cross(q,u);double gamma=dot(e,w)/det;if(gamma<0||beta+gamma>1)return false;
 double dist=dot(v,w)/det;return dist>=0&&dist<=1;
}
struct Box{V lo{1e30,1e30,1e30},hi{-1e30,-1e30,-1e30};
 void add(V v){for(int j=0;j<3;j++){lo[j]=std::min(lo[j],v[j]);hi[j]=std::max(hi[j],v[j]);}}
 bool overlaps(const Box &b)const{for(int j=0;j<3;j++)if(hi[j]<b.lo[j]||lo[j]>b.hi[j])return false;return true;}
};
struct Node{Box box;int left=-1,right=-1,start,end;};
struct Mesh{std::vector<Node> nodes;std::vector<Tri> faces;
 int tree(int a,int b,const V* p){int i=nodes.size();nodes.push_back({{},-1,-1,a,b});if(b-a<=4)return i;
 Box bounds;for(int t=a;t<b;t++)for(int v:faces[t])bounds.add(p[v]);int axis=0;for(int j=1;j<3;j++)if(bounds.hi[j]-bounds.lo[j]>bounds.hi[axis]-bounds.lo[axis])axis=j;int mid=(a+b)/2;
 std::nth_element(faces.begin()+a,faces.begin()+mid,faces.begin()+b,[&](Tri t,Tri u){return p[t[0]][axis]+p[t[1]][axis]+p[t[2]][axis]<p[u[0]][axis]+p[u[1]][axis]+p[u[2]][axis];});
 int l=tree(a,mid,p),r=tree(mid,b,p);nodes[i].left=l;nodes[i].right=r;return i;}
 void update(const V*p){for(int i=int(nodes.size())-1;i>=0;i--){auto &n=nodes[i];n.box=Box();if(n.left<0){for(int t=n.start;t<n.end;t++)for(int v:faces[t])n.box.add(p[v]);}else{for(int c:{n.left,n.right}){n.box.add(nodes[c].box.lo);n.box.add(nodes[c].box.hi);}}}}
 bool hit(int i,const Mesh& m,int j,const V*p){const auto &a=nodes[i];const auto &b=m.nodes[j];if(!a.box.overlaps(b.box))return false;
 if(a.left>=0&&(b.left<0||a.end-a.start>=b.end-b.start))return hit(a.left,m,j,p)||hit(a.right,m,j,p);
 if(b.left>=0)return hit(i,m,b.left,p)||hit(i,m,b.right,p);
 for(int t=a.start;t<a.end;t++)for(int u=b.start;u<b.end;u++)for(int v=0;v<3;v++){
 auto x=faces[t],y=m.faces[u];if(edge(p[x[v]],p[x[(v+1)%3]],y,p)||edge(p[y[v]],p[y[(v+1)%3]],x,p))return true;
 }return false;}
};
extern "C" void collisions(const V* p,int frames,int verts,const Tri*t,const int* off,int* result){
 Mesh m[5];for(int i=0;i<5;i++){m[i].faces.assign(t+off[i],t+off[i+1]);m[i].tree(0,m[i].faces.size(),p);}
 for(int f=0;f<frames;f++,p+=verts){for(auto &d:m)d.update(p);int mask=0,n=0;for(int i=0;i<5;i++)for(int j=i+1;j<5;j++,n++)if(m[i].hit(0,m[j],0,p))mask|=1<<n;result[f]=mask;}
}
extern "C" void between(const V* p,int frames,int verts,const Tri*t,const int* off,int* result){
 Mesh m[10];for(int i=0;i<10;i++){m[i].faces.assign(t+off[i],t+off[i+1]);m[i].tree(0,m[i].faces.size(),p);}
 for(int f=0;f<frames;f++,p+=verts){for(auto &d:m)d.update(p);int mask=0;for(int i=0;i<5;i++)for(int j=5;j<10;j++)if(m[i].hit(0,m[j],0,p))mask|=1<<(5*i+j-5);result[f]=mask;}
}
// Five digit surfaces against the disjoint native palm surface. Shared
// boundary faces are excluded by the caller, so ordinary skin connectivity
// is not reported as penetration.
extern "C" void palm_collisions(const V* p,int frames,int verts,const Tri*t,const int* off,int* result){
 Mesh m[6];for(int i=0;i<6;i++){m[i].faces.assign(t+off[i],t+off[i+1]);if(!m[i].faces.empty())m[i].tree(0,m[i].faces.size(),p);}
 for(int f=0;f<frames;f++,p+=verts){for(auto &d:m)if(!d.faces.empty())d.update(p);int mask=0;
  if(!m[5].faces.empty())for(int i=0;i<5;i++)if(!m[i].faces.empty()&&m[i].hit(0,m[5],0,p))mask|=1<<i;
  result[f]=mask;}
}
