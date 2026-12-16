#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;
struct V{
 double x,y,z;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double k)const{return{x*k,y*k,z*k};}
 double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
 double len()const{return sqrt(dot(*this)+1e-22);}
};
#include "contacts.h"
struct Edge{int i,j;double rest,k;};
extern "C" void spill(int n,V*x,double*r,int*id,int ne, int*edges,int frames,V*out,double*pose,int food,double*exchange,int paste){
 vector<Edge>E;
 for(int a=0;a<ne;a++){int i=edges[3*a],j=edges[3*a+1];E.push_back({i,j,(x[i]-x[j]).len(),edges[3*a+2]*.01});}
 vector<V>p(x,x+n);vector<int>next(n),head(1<<19);vector<double>w(n);
 for(int i=0;i<n;i++)w[i]=i>=food?4.:1/max(1.,pow(r[i]*650,2));
 auto hash=[](int a,int b,int c){return (a+b*128+c*16384)&524287;};
 double dt=1./300;
 // Wet strands can slip past one another. Starch patches on the plate
 // retard individual strands until they peel away from the surface.
 vector<double> tack(n);
 for(int i=0;i<n;i++){
  double u=fmod((id[i]+1)*.61803398875,1.);
  tack[i]=i>=food?.024:.09+3.3*pow(u,4);
 }
 auto angle=[](double t){
  auto smooth=[](double u){u=clamp(u,0.,1.);return u*u*(3-2*u);};
  return .68*smooth((t-.10)/.74)+1.36*smooth((t-.69)/1.02);
 };
 // Solve the coupled linearized distance constraints of each chain.
 // Unit diagonal masses make J J^T tridiagonal within each strand.
 vector<double> rest(n),rhs(n),upper(n);
 vector<V> dir(n);
 vector<int> links;
 for(auto e:E)if(e.k==1 && e.j==e.i+1){links.push_back(e.i);rest[e.i]=e.rest;}
 auto project=[&](){
  for(int i:links){
   V delta=x[i+1]-x[i];double L=delta.len();
   dir[i]=delta*(1/L);
   double lo=i&&rest[i-1]?-dir[i].dot(dir[i-1]):0.;
   double inv=1./(2.012+(i?lo*lo*upper[i-1]:0.));
   upper[i]=-inv;
   rhs[i]=(L-rest[i]-(i?lo*rhs[i-1]:0.))*inv;
  }
  for(auto it=links.rbegin();it!=links.rend();++it){
   int i=*it;
   if(rest[i+1])rhs[i]-=upper[i]*dir[i].dot(dir[i+1])*rhs[i+1];
   V q=dir[i]*(.88*rhs[i]); x[i]=x[i]+q;x[i+1]=x[i+1]-q;
  }
 };
 for(int f=-30;f<frames;f++){
 for(int sub=0;sub<10;sub++){
 double t=max(0.,((f-1)*10+sub+1)*dt);
 auto ease=[](double u){u=clamp(u,0.,1.);return u*u*(3-2*u);};
 double a=angle(t),c=cos(a),s=sin(a);
 double cx=-.062*ease(t/.86)-.03*ease((t-.8)/.6),cz=.14*s+.074*ease(t/.55);
 if(f>=0){pose[3*f]=a;pose[3*f+1]=cx;pose[3*f+2]=cz;}
 fill(head.begin(),head.end(),-1);
 for(int i=0;i<n;i++){
 V v=(x[i]-p[i])*(f<-12?.54:.995);v.z-=9.81*dt*dt;
 p[i]=x[i];x[i]=x[i]+v*min(1.,.005/v.len());
 int h=hash(floor(x[i].x*160),floor(x[i].y*160),floor(x[i].z*160));
 next[i]=head[h];head[h]=i;
 }
 vector<Edge> pairs,caps;
 for(int i=0;i<n;i++){
 int m=ceil((r[i]+.0026)*160);
 for(int k=-m;k<=m;k++)for(int b=-m;b<=m;b++)for(int l=-m;l<=m;l++){
 int h=hash(floor(x[i].x*160)+k,floor(x[i].y*160)+b,floor(x[i].z*160)+l);
 for(int j=head[h];j>=0;j=next[j]){
 if(r[i]<r[j]||(r[i]==r[j]&&i<=j)||(id[i]==id[j]&&(!rest[id[i]]||abs(i-j)<=3)))continue;
 double d=(r[i]+r[j]);V v=x[j]-x[i];
 if(rest[i]&&rest[j]){
  if(v.dot(v)<(d+.005)*(d+.005)){
   double u,b;V sep=closest(x,i,j,u,b);
   if(sep.dot(sep)<(d+.0012)*(d+.0012))caps.push_back({i,j,d,0});
  }
  continue;
 }
 if(i>=paste&&i<food&&j>=paste&&j<food){
  if(v.dot(v)<.0038*.0038)pairs.push_back({i,j,d,.5});
  continue;
 }
 if(i>=food||j>=food)d*=.94;
 if(v.dot(v)<(d+.001)*(d+.001))pairs.push_back({i,j,d,w[i]/(w[i]+w[j])});
 }}}
 for(int it=0;it<5;it++){
 for(auto e:E){V d=x[e.i]-x[e.j];V corr=d*(.5*e.k*(1-e.rest/d.len()));x[e.i]=x[e.i]-corr;x[e.j]=x[e.j]+corr;}
 for(auto e:pairs){int i=e.i,j=e.j;V d=x[i]-x[j];double L=d.len();
  if(i>=paste&&i<food&&j>=paste&&j<food){
   // Cohesive shear-thinning paste. No persistent distance constraints.
   double gap=L-e.rest, kernel=clamp(1.-gap/.0016,0.,1.);
   V slip=d-(p[i]-p[j]);
   double drag=.14*kernel/(1+slip.len()/.00085);
   V q=(d*((-.45*min(gap,0.)-.032*max(gap,0.)*kernel)/L)-slip*drag)*.5;
   x[i]=x[i]+q;x[j]=x[j]-q;continue;
  }
  if(i>=food||j>=food){
   // Pressure, viscous entrainment and a short meniscus at the free surface.
   // Apply each correction in inverse mass proportions to conserve momentum.
   double gap=L-e.rest;
   if(gap>.00068)continue;
   double wet=1.-max(0.,gap)/.00068;
   V slip=d-(p[i]-p[j]);
   V corr=d*((-.36*min(gap,0.)-.009*max(gap,0.)*wet)/L)-slip*(.028*wet);
   x[i]=x[i]+corr*e.k;x[j]=x[j]-corr*(1-e.k);
   if(f>=0&&i<food)exchange[f]+=corr.len()*e.k;
   continue;
  }
  if(L>e.rest)continue;
 V normal=d*(1/L),dv=d-(p[i]-p[j]);V corr=normal*((e.rest-L)*(.62))-(dv-normal*dv.dot(normal))*.0035;
 x[i]=x[i]+corr*e.k;x[j]=x[j]-corr*(1-e.k);}
 for(auto e:caps){
  int i=e.i,j=e.j;double u,v;V d=closest(x,i,j,u,v);
  double l=d.len(),target=e.rest*(.78+.22*ease((f+30+sub*.1)/9));
  double gap=l-target;
  if(gap>=.00044)continue;
  V normal=d*(1/l);
  V relative=(x[i]-p[i])*(1-u)+(x[i+1]-p[i+1])*u-(x[j]-p[j])*(1-v)-(x[j+1]-p[j+1])*v;
  V tangent=relative-normal*relative.dot(normal);
  // Local bridge ruptures on separation. Coulomb friction acts only under load.
  double bridge=clamp(1-max(gap,0.)/.00044,0.,1.);
  double pressure=.46*max(-gap,0.);
  double friction=min(.48,.42*pressure/tangent.len());
  V correction=normal*(pressure-.00000085*bridge)-tangent*friction-relative*(.056*bridge);

  double den=w[i]*(u*u+(1-u)*(1-u))+w[j]*(v*v+(1-v)*(1-v));
  V q=correction*(1/den);
  x[i]=x[i]+q*((1-u)*w[i]);x[i+1]=x[i+1]+q*(u*w[i]);
  x[j]=x[j]-q*((1-v)*w[j]);x[j+1]=x[j+1]-q*(v*w[j]);
 }
 if(it>=2)project(); if(it==4)project();
 for(int i=0;i<n;i++){
 V &u=x[i];double X=c*(u.x-cx)-s*(u.z-cz),Z=s*(u.x-cx)+c*(u.z-cz),R=hypot(X,u.y);
 if(R<.139&&Z>-.014){
 double v=clamp((R-.097)/.041,0.,1.),H=.023*pow(v*v*(3-2*v),.9);
 bool chilli=i>=paste&&i<food;
 // Food solids in the paste have different wetting and yield thresholds.
 // A small fraction of the coarse pulp grips the plate as the bulk runs off.
 double wetting=fmod((i+1)*.61803398875,1.);
 double grip=chilli?pow(wetting,6):0.;
 double stick=chilli?.00039+.00036*grip:i>=food?.00011:0.;
 if(Z<H+r[i]+stick&&Z>H-.015){
 double slope=3.36*v*(1-v)/max(R,.0001);
 V N={s-c*X*slope,-u.y*slope,c+s*X*slope};N=N*(1/N.len());
 V surf={cx+c*X+s*Z,u.y,cz-s*X+c*Z};
 double ap=angle(t-dt);
 V prev={-.062*ease((t-dt)/.86)-.03*ease((t-dt-.8)/.6)+cos(ap)*X+sin(ap)*Z,u.y,.14*sin(ap)+.074*ease((t-dt)/.55)-sin(ap)*X+cos(ap)*Z};
 V rel=prev-p[i];V tangent=rel-N*rel.dot(N);double pen=(H+r[i]-Z)/sqrt(1+slope*slope*R*R);
 if(chilli||i>=food){
  // Pin the wetting layer even past vertical. Tangential drag persists
  // after the normal component of gravity changes sign.
  double drag=chilli?.086+.65*grip:.004+.012*wetting;
  // Adhesion acts only across the wetting gap. Damp separation relative
  // to the moving plate while keeping penetration correction one-sided.
  u=u+N*(pen<0?pen*(.31+.48*grip):pen)-tangent*(drag*clamp(1+pen/stick,0.,1.));
 }else u=u+N*pen-tangent*min(.94,tack[i]*max(0.,c)*(pen+.000016)/tangent.len());
 }}
 double floorZ=r[i]-.0045;if(u.z<floorZ){u.z=floorZ;double drag=i>=food?.030:i>=paste?.23:.31;u.x+=drag*(p[i].x-u.x);u.y+=drag*(p[i].y-u.y);}
 if(u.z<.012){
  // Rounded, rotated inner tray wall in tray-local coordinates.
  double C=cos(.085),S=sin(.085),a=C*(u.x-.009)+S*u.y,b=C*u.y-S*(u.x-.009);
  double x0=clamp(a,-.161,.161),y0=clamp(b,-.124,.124);
  double k=min(1.,(.024-r[i]+.006*ease((u.z+.0045)/.0165))/(hypot(a-x0,b-y0)+1e-14));
  a=x0+k*(a-x0);b=y0+k*(b-y0);
  u.x=.009+C*a-S*b;u.y=S*a+C*b;
 }
 }
 }
 }
 if(f>=0)copy(x,x+n,out+n*f);
 }
}

// Rebuild the broad phase at each cached pose. Resolve residual compression,
// then bound the tube radius at both endpoints by the available clearance.
extern "C" int clearance(int n,V*x,double*r,int*id,double*scale,double*pose,int iterations){
 vector<int> head(1<<19),next(n),links;
 vector<double> length(n);
 for(int i=0;i<n-1;i++)if(id[i]==id[i+1]){links.push_back(i);length[i]=(x[i+1]-x[i]).len();}
 auto hash=[](int a,int b,int c){return (a+b*128+c*16384)&524287;};
 double c=cos(pose[0]),s=sin(pose[0]);
 int count=0;
 for(int it=0;it<=iterations;it++){
  bool last=it==iterations,finish=it>=5;double target=finish?.68:1.018;
  double cell=.004;
  for(int i:links)cell=max(cell,.0041+(x[i+1]-x[i]).len());
  fill(head.begin(),head.end(),-1);
  for(int i:links){
   V m=(x[i]+x[i+1])*(.5/cell);
   int a=floor(m.x),b=floor(m.y),h=floor(m.z);
   for(int k=-1;k<=1;k++)for(int l=-1;l<=1;l++)for(int t=-1;t<=1;t++){
    for(int j=head[hash(a+k,b+l,h+t)];j>=0;j=next[j]){
     if(id[i]==id[j]&&i-j<=2)continue;
     double R=r[i]+r[j],u,v;
     if(iterations==0)R=r[i]*max(scale[i],scale[i+1])+r[j]*max(scale[j],scale[j+1]);
     V d=closest(x,i,j,u,v);
     double L=d.len();
     
     if(last){
      if(L<R)count++;
      if(iterations==0)continue;
      double ratio=.998*L/R;
      for(int p:{i,i+1,j,j+1})scale[p]=min(scale[p],ratio);
     }else if(L<R*target){
      if(L<1e-8){
       V a=x[i+1]-x[i],b=x[j+1]-x[j];
       V normal={a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
       d=normal.len()>1e-10?normal:V{0,0,1};d=d*(1e-8/d.len());L=d.len();
      }
      V q=d*(.78*(target*R-L)/(L*(u*u+(1-u)*(1-u)+v*v+(1-v)*(1-v))));
      x[i]=x[i]+q*(1-u);x[i+1]=x[i+1]+q*u;
      x[j]=x[j]-q*(1-v);x[j+1]=x[j+1]-q*v;
     }
    }
   }
   int key=hash(a,b,h);next[i]=head[key];head[key]=i;
  }
  if(!last&&!finish)for(int pass=0;pass<5;pass++)for(int i:links){
   V d=x[i+1]-x[i],q=d*(.5*(1-length[i]/d.len()));
   x[i]=x[i]+q;x[i+1]=x[i+1]-q;
  }
  if(!last&&!finish)for(int i=0;i<n;i++){
   x[i].z=max(x[i].z,r[i]-.0045);
   double X=c*(x[i].x-pose[1])-s*(x[i].z-pose[2]),Z=s*(x[i].x-pose[1])+c*(x[i].z-pose[2]);
   double R=hypot(X,x[i].y),v=clamp((R-.097)/.041,0.,1.),H=.023*pow(v*v*(3-2*v),.9);
   if(R<.139&&Z>H-.002&&Z<H+r[i])x[i]=x[i]+V{s,0,c}*min(.0003,H+r[i]-Z);
  }
 }
 return count;
}
