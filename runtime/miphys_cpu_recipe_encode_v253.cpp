// Batched float64 interpolation of the frozen directional MC table.
// No pruning, angular quantization, probability renormalization, or fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <vector>

extern "C" int encode230(int rays,int nf,int nt,int nz,int grid,int np,int na,
 const double* polar,const double* azimuth,const double* normals,const double* size,
 const uint32_t* index,const double* direction,const double* entry,
 uint64_t* tags,double* coordinates,char* error,int error_size){
 try{
  if(grid<1||grid>16||np<2||np>256||na<1||na>256||uint64_t(nf)*nt*nz>UINT32_MAX)
   throw std::runtime_error("MC table dimensions exceed the lossless recipe tag");
  const double degrees=180.0/std::acos(-1.0);
  for(int k=0;k<rays;k++){
   if(index[k]>=uint64_t(nf)*nt*nz)throw std::runtime_error("Detector index outside directional table");
   const int f=index[k]/(nt*nz),t=(index[k]/nz)%nt,z=index[k]%nz;const double* n=normals+3*f;const double* d=direction+3*k;
   const double normal=d[0]*n[0]+d[1]*n[1]+d[2]*n[2];
   if(!(normal>0))throw std::runtime_error("Photon does not enter selected detector face");
   const double p=std::acos(std::clamp(normal,-1.0,1.0))*degrees;
   if(p>polar[np-1]+1e-8)throw std::runtime_error("Directional angular coverage exceeded; extend detector characterization");
   double a=std::atan2(d[2],-d[0]*n[1]+d[1]*n[0])*degrees;if(a<0)a+=360;
   const double u0=entry[2*k]/size[0]+.5,v0=entry[2*k+1]/size[1]+.5;
   if(u0 < -1e-9||u0 > 1+1e-9||v0 < -1e-9||v0 > 1+1e-9)throw std::runtime_error("Entrance position outside characterized face");
   const int u=std::min(grid-1,int(std::floor(std::max(u0,0.)*grid))),v=std::min(grid-1,int(std::floor(std::max(v0,0.)*grid)));
   const int ip=std::clamp(int(std::lower_bound(polar,polar+np,p)-polar),1,np-1);
   const double wp=std::clamp((p-polar[ip-1])/(polar[ip]-polar[ip-1]),0.0,1.0);
   const int ia=int(std::upper_bound(azimuth,azimuth+na,a)-azimuth),lo=(ia+na-1)%na,hi=ia%na;
   const double a0=azimuth[lo],a1=azimuth[hi]+(hi==0?360:0);if(a<a0)a+=360;const double wa=(a-a0)/(a1-a0);

   tags[k]=uint64_t(index[k])|(uint64_t(u)<<32)|(uint64_t(v)<<36)
      |(uint64_t(ip-1)<<40)|(uint64_t(lo)<<48)|(uint64_t(hi)<<56);
   coordinates[2*k]=wp;coordinates[2*k+1]=wa;
  }return 0;
 }catch(const std::exception& e){std::snprintf(error,error_size,"%s",e.what());return 1;}
}
