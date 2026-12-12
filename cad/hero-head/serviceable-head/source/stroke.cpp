// Continuous translational triangle sweep. Intersect the time interval of
// overlap along each separating axis. The 3D axes use the triangle normals,
// edge pairs and in-plane edge normals for coplanar triangles.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
struct Vec { double x,y,z;
    Vec operator+(Vec b) const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator-(Vec b) const {return {x-b.x,y-b.y,z-b.z};}
    double dot(Vec b) const {return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b) const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double operator[](int i) const {return i==0?x:i==1?y:z;}
};
struct Triangle {
    Vec a,b,c,n,e[3];
    double lo[3],hi[3];
    Triangle(const Vec *p,Vec delta):a(p[0]),b(p[1]),c(p[2]){
        e[0]=b-a;e[1]=c-b;e[2]=a-c;
        n=e[0].cross(e[1]);
        for(int i=0;i<3;i++){
            lo[i]=min({a[i],b[i],c[i]})+min(0.,delta[i]);
            hi[i]=max({a[i],b[i],c[i]})+max(0.,delta[i]);
        }
    }
    double bottom(Vec k) const{return min({a.dot(k),b.dot(k),c.dot(k)});}
    double top(Vec k) const{return max({a.dot(k),b.dot(k),c.dot(k)});}
};
bool hit(const Triangle &a,const Triangle &b,Vec d,double &start){
    double end=1;
    auto overlap=[&](Vec k){
        auto speed=d.dot(k),low=b.bottom(k)-a.top(k),high=b.top(k)-a.bottom(k);
        if(abs(speed)<1.e-13)return low<=1.e-12 && high>=-1.e-12;
        if(speed<0)swap(low,high);
        start=max(start,low/speed); end=min(end,high/speed);
        return start<=end;
    };
    if(!overlap(a.n)||!overlap(b.n))return false;
    for(auto ea:a.e)for(auto eb:b.e)if(!overlap(ea.cross(eb)))return false;
    for(auto ea:a.e)if(!overlap(ea.cross(a.n)))return false;
    for(auto eb:b.e)if(!overlap(eb.cross(b.n)))return false;
    return true;
}
extern "C" double stroke(const Vec *va,int na,const Vec *vb,int nb,const Vec *delta){
    Vec d=*delta;double earliest=2.;vector<Triangle> others;
    for(int i=0;i<nb;++i){
        Triangle t(vb+3*i,{0,0,0});if(t.n.dot(t.n)>1.e-20)others.push_back(t);
    }
    for(int i=0;i<na;++i){
        Triangle a(va+3*i,d);if(a.n.dot(a.n)<1.e-20)continue;
        for(const Triangle &b:others){
            if(a.lo[0]>b.hi[0]||a.lo[1]>b.hi[1]||a.lo[2]>b.hi[2]||a.hi[0]<b.lo[0]||a.hi[1]<b.lo[1]||a.hi[2]<b.lo[2])continue;
            double t=0.; if(hit(a,b,d,t))earliest=min(earliest,t);
            if(earliest==0.)return 0;
        }
    }
    return earliest;
}
