// Saved-event attenuation decoder. Plane intersection and merge are build-only.
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
struct XY { uint64_t t, bits; uint32_t n, first; int32_t dx,dy; };
struct Z { uint64_t t; uint16_t n,first; int32_t dz; };
static_assert(sizeof(XY)==32 && sizeof(Z)==16,"wire layout");
extern "C" {
uint64_t order309(const XY* x,const Z* z,const double* xt,const double* zt,uint8_t* out) {
 uint64_t bit=0;
 for(int a=0;a<4;a++)for(int b=0;b<4;b++){
  auto &X=x[(a/2)*2+b/2];auto &Y=z[(a%2)*2+b%2];uint32_t i=0,j=0;
  while(i<X.n||j<Y.n){bool axial=i==X.n||(j<Y.n&&zt[Y.t+j]<xt[X.t+i]);
   if(axial){out[bit/8]|=uint8_t(1<<(bit%8));j++;}else i++;bit++;
  }
 }
 return (bit+7)/8;
}
// mode=0: build-time reference labels/exceptions; mode=1: map-dependent decode.
// Overrides key encodes path (4 bits) and event (12 bits); caller adds pair bits.
int pair309(int mode,const XY* x,const Z* z,const double* xt,const double* zt,const uint8_t* axes,
 const uint8_t* order,const double* scales,const double* endpoints,const double* low,const double* spacing,const int32_t* dims,
 const double* mu,uint64_t mu_n,const uint32_t* overrides,uint32_t count,double* result,uint32_t* found,uint32_t capacity){
 uint64_t bit=0;uint32_t ov=0,nfound=0;double mean=0;
 for(int a=0;a<4;a++)for(int b=0;b<4;b++){
  int q=a*4+b;auto &X=x[(a/2)*2+b/2];auto &Y=z[(a%2)*2+b%2];
  int64_t voxel=int64_t(X.first)+int64_t(Y.first)*dims[0]*dims[1];
  uint32_t i=0,j=0;double previous=0,tau=0;
  for(uint32_t e=0;e<=X.n+Y.n;e++){
   bool axial=false;double t=1;
   if(e<X.n+Y.n){axial=(order[bit/8]>>(bit%8))&1;bit++;
    if((axial&&j>=Y.n)||(!axial&&i>=X.n))return -1;
    t=axial?zt[Y.t+j]:xt[X.t+i];
   }
   if(t<previous||t>1||!std::isfinite(t))return -2;
   uint32_t key=(q<<12)|e;int64_t v=voxel;
   if(t>previous){
    if(mode==0){
     int64_t ref=0,stride=1;double mid=(previous+t)*.5;
     for(int k=0;k<3;k++){
      double p=endpoints[q*6+k]+mid*(endpoints[q*6+3+k]-endpoints[q*6+k]);
      int64_t c=int64_t(std::floor((p-low[k])/spacing[k]));c=std::max(int64_t(0),std::min(int64_t(dims[k]-1),c));
      ref+=c*stride;stride*=dims[k];
     }
     if(ref!=v){if(nfound>=capacity)return -3;found[2*nfound]=key;found[2*nfound+1]=uint32_t(ref);nfound++;}
    }else{
     if(ov<count&&overrides[2*ov]==key){v=overrides[2*ov+1];ov++;}
     if(v<0||uint64_t(v)>=mu_n)return -4;
     tau+=mu[v]*((t-previous)*scales[q]);
    }
   }
   previous=t;
   if(e<X.n+Y.n){if(axial){voxel+=Y.dz;j++;}else{auto ax=(axes[(X.bits+i)/8]>>((X.bits+i)%8))&1;voxel+=ax?X.dy:X.dx;i++;}}
  }
  if(mode==1)mean+=scales[16+q]*std::exp(-tau);
 }
 if(mode==1){if(ov!=count||!std::isfinite(mean)||mean<0||mean>1+1e-12)return -5;*result=std::min(1.,mean);}
 return mode==0?int(nfound):0;
}
}
