// Conservative obstacle sampling and 26-neighbour A* for lead routing, in grid coordinates.
#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>
struct Vec {
  double x, y, z;
  Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
  Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
  Vec operator*(double k) const {return {x*k,y*k,z*k};}
  double sq() const {return x*x+y*y+z*z;}
};
struct Grid {
  int X,Y,Z;
  unsigned char *occ;
  void add(Vec p) {
    int x=std::lround(p.x),y=std::lround(p.y),z=std::lround(p.z);
    if(x>=0&&y>=0&&z>=0&&x<X&&y<Y&&z<Z) occ[(x*Y+y)*Z+z]=1;
  }
  void triangle(Vec a,Vec b,Vec c) {
    double ab=(a-b).sq(),bc=(b-c).sq(),ac=(a-c).sq();
    if(std::max({ab,bc,ac})<.48){add(a);add(b);add(c);return;}
    if(ab>=bc&&ab>=ac){Vec d=(a+b)*.5;triangle(a,d,c);triangle(d,b,c);}
    else if(ac>=bc){Vec d=(a+c)*.5;triangle(a,b,d);triangle(d,b,c);}
    else{Vec d=(b+c)*.5;triangle(a,b,d);triangle(a,d,c);}
  }
};
extern "C" void raster(unsigned char* v,int X,int Y,int Z,Vec* xyz,int* f,int count){
  Grid g{X,Y,Z,v};
  for(int i=0;i<count;i++,f+=3)g.triangle(xyz[f[0]],xyz[f[1]],xyz[f[2]]);
}
extern "C" int search(const float* cost,int X,int Y,int Z,int s,int e,int* out,int cap){
  using Pair=std::pair<float,int>;
  std::priority_queue<Pair,std::vector<Pair>,std::greater<Pair>> queue;
  const int plane=Y*Z;
  std::vector<float> dist(X*plane,1e30f);std::vector<int> prev(X*plane,-1);
  int tx=e/plane,ty=e/Z%Y,tz=e%Z;
  dist[s]=0;queue.push({0,s});
  while(!queue.empty()){
    auto item=queue.top();queue.pop();int i=item.second;
    if(i==e)break;
    int x=i/plane,y=(i/Z)%Y,z=i%Z;
    if(item.first>dist[i]+std::hypot(x-tx,y-ty,z-tz)+.001)continue;
    for(int a=-1;a<=1;a++)for(int b=-1;b<=1;b++)for(int c=-1;c<=1;c++){
      if(!a&&!b&&!c)continue;
      if(x+a<1||y+b<1||z+c<1||x+a>=X-1||y+b>=Y-1||z+c>=Z-1)continue;
      int j=i+a*plane+b*Z+c;
      float next=dist[i]+std::sqrt(float(a*a+b*b+c*c))*(1+cost[j]);
      if(next>=dist[j])continue;
      prev[j]=i;dist[j]=next;queue.push({next+float(std::hypot(x+a-tx,y+b-ty,z+c-tz)),j});
    }
  }
  int i=e,n=0;while(i!=s&&i>=0&&n<cap){out[n++]=i;i=prev[i];}
  return i==s?n:0;
}
// Closest point to triangle, returning squared distance. Includes the degenerate edge case.
inline double dot(Vec a, Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline double edgeSq(Vec p,Vec a,Vec v){
  return (p-(a+v*std::clamp(dot(p-a,v)/std::max(1.e-18,v.sq()),0.,1.))).sq();
}
inline double pointSq(Vec p,Vec a,Vec b,Vec c){
  Vec ab=b-a,ac=c-a,ap=p-a;
  double aa=ab.sq(),bb=ac.sq(),abac=dot(ab,ac),d=aa*bb-abac*abac;
  if(d>1e-14){
    double x=(bb*dot(ap,ab)-abac*dot(ap,ac))/d;
    double y=(aa*dot(ap,ac)-abac*dot(ap,ab))/d;
    if(x>=0&&y>=0&&x+y<=1)return (ap-ab*x-ac*y).sq();
  }
  return std::min({edgeSq(p,a,ab),edgeSq(p,a,ac),edgeSq(p,b,c-b)});
}
extern "C" void check(Vec *v,int *f,int nf,Vec* pts,int np,double* d2,int* closest,int id){
  // Break each path into short runs. Reject whole runs beyond a local triangle box.
  for(int start=0;start<np;start+=20){
    int end=std::min(np,start+20);
    Vec lo=pts[start],hi=lo;
    for(int i=start;i<end;i++){
      auto p=pts[i];
      lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
      hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
    for(int j=0;j<nf;j++){
      Vec a=v[f[3*j]],b=v[f[3*j+1]],c=v[f[3*j+2]];
      if(std::max({a.x,b.x,c.x})<lo.x-4||std::min({a.x,b.x,c.x})>hi.x+4)continue;
      if(std::max({a.y,b.y,c.y})<lo.y-4||std::min({a.y,b.y,c.y})>hi.y+4)continue;
      if(std::max({a.z,b.z,c.z})<lo.z-4||std::min({a.z,b.z,c.z})>hi.z+4)continue;
      for(int i=start;i<end;i++){
        double d=pointSq(pts[i],a,b,c);
        if(d<d2[i]){d2[i]=d;closest[i]=id;}
      }
    }
  }
}
