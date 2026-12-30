// Float64 equivalent of the frozen NumPy clip_rays on guarded finite inputs.
// Each ray sees the same three box axes and ordered scanner-bore planes.
// No plane pruning, approximate reciprocal, reassociation or fused operations.
#include <cstdint>
#include <limits>

// NumPy minimum/maximum choose the second operand on an equal finite value,
// including opposite signed zeros. NaN-bearing inputs use Python's fallback.
static inline double npmin(double a,double b){return a<b?a:b;}
static inline double npmax(double a,double b){return a>b?a:b;}

extern "C" void clip_rays_f64(int64_t count,int64_t planes,
 const double* a,const double* b,const double* low,const double* high,
 const double* normals,double radius,double* enter,double* leave,uint8_t* valid){
 const double inf=std::numeric_limits<double>::infinity();
 for(int64_t i=0;i<count;i++){
  const double* aa=a+3*i;const double* bb=b+3*i;
  double d[3]={bb[0]-aa[0],bb[1]-aa[1],bb[2]-aa[2]};
  double en=0.,ex=1.;bool ok=true;
  for(int k=0;k<3;k++){
   bool moving=d[k]!=0.;
   ok=ok&&(moving||(aa[k]>=low[k]&&aa[k]<high[k]));
   double t0=0.,t1=0.;
   if(moving){t0=(low[k]-aa[k])/d[k];t1=(high[k]-aa[k])/d[k];}
   en=npmax(en,moving?npmin(t0,t1):-inf);
   ex=npmin(ex,moving?npmax(t0,t1):inf);
  }
  for(int64_t j=0;j<planes;j++){
   const double* n=normals+3*j;
   double den=d[0]*n[0]+d[1]*n[1];
   double dist=(radius-aa[0]*n[0])-aa[1]*n[1];
   double t=0.;if(den!=0.)t=dist/den;
   en=npmax(en,den<0.?t:-inf);
   ex=npmin(ex,den>0.?t:inf);
   ok=ok&&((den!=0.)||(dist>=0.));
  }
  enter[i]=en;leave[i]=ex;valid[i]=uint8_t(ok&&(ex>en));
 }
}
