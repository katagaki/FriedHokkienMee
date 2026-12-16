// Minimum separation of two finite capsules. Return barycentric coordinates
// so both endpoints receive the contact impulse, including end-on hits.
inline V closest(V* x,int i,int j,double& a,double& b){
 V u=x[i+1]-x[i],v=x[j+1]-x[j],d=x[i]-x[j];
 double A=u.dot(u)+1e-23,B=u.dot(v),C=v.dot(v)+1e-23,D=u.dot(d),E=v.dot(d);
 a=clamp((B*E-C*D)/max(1.e-28,A*C-B*B),0.,1.);
 b=clamp((E+B*a)/C,0.,1.);
 a=clamp((B*b-D)/A,0.,1.);
 return d+u*a-v*b;
}
