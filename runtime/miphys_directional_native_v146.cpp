// Batched float64 interpolation of the frozen directional MC table.
// No pruning, angular quantization, probability renormalization, or fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <vector>
extern "C" int directional_lookup(
 int rays,int nf,int nt,int nz,int grid,int np,int na,int maxout,
 const double* polar,const double* azimuth,const double* normals,const double* size,
 const uint64_t* cellptr,const int32_t* delta,const double* probability,
 const uint32_t* index,const double* direction,const double* entry,
 uint64_t* ptr,uint32_t* ids,double* values,char* error,int error_size) {
 try {
  const double degrees=180.0/std::acos(-1.0);uint64_t used=0;ptr[0]=0;
  std::unordered_map<uint32_t,int> positions;positions.reserve(maxout);
  std::vector<uint32_t> out;std::vector<double> probs;out.reserve(maxout);probs.reserve(maxout);
  for(int k=0;k<rays;k++) {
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
   positions.clear();out.clear();probs.clear();
   for(int level=0;level<2;level++) {
    const int pi=ip-1+level;const double w=level?wp:1-wp;if(w<=0)continue;
    for(int side=0;side<(pi==0?1:2);side++) {
     const int ai=side?hi:lo;const double h=pi==0?1.0:side?wa:1-wa;if(h<=0)continue;
     const uint64_t cell=(((uint64_t(t)*nz+z)*grid+u)*grid+v)*(1+(np-1)*na)+(pi==0?0:1+(pi-1)*na+ai);
     for(uint64_t e=cellptr[cell];e<cellptr[cell+1];e++) {
      const uint32_t dest=((f+delta[3*e])%nf)*nt*nz+(t+delta[3*e+1])*nz+z+delta[3*e+2];
      const double value=(w*h)*probability[e];auto found=positions.find(dest);
      if(found==positions.end()){positions.emplace(dest,int(out.size()));out.push_back(dest);probs.push_back(value);}else probs[found->second]+=value;
     }
    }
   }
   if(out.size()>size_t(maxout))throw std::runtime_error("Directional response exceeds output bound");
   double total=0;for(size_t e=0;e<out.size();e++){ids[used]=out[e];values[used]=probs[e];total+=probs[e];used++;}
   if(total>1+2e-12)throw std::runtime_error("Interpolation creates probability");
   ptr[k+1]=used;
  }
  return 0;
 } catch(const std::exception& e){std::snprintf(error,error_size,"%s",e.what());return 1;}
}

// Preparation needs the union of measured pairs, not a Python product per ray.
#include <unordered_set>
extern "C" int directional_topology(int rays,uint64_t detectors,uint64_t capacity,
 const uint64_t* lp,const uint32_t* li,const double* lv,
 const uint64_t* rp,const uint32_t* ri,const double* rv,
 const int64_t* blocks,const double* channels,const double* weight,
 uint64_t* output,uint64_t* count,uint64_t* active,char* error,int error_size) {
 try {
  std::unordered_set<uint64_t> keys;keys.reserve(std::min(capacity,uint64_t(65536)));*active=0;
  for(int k=0;k<rays;k++) {
   if(weight[k]<=0)continue;bool used=false;
   for(uint64_t l=lp[k];l<lp[k+1];l++) {
    double a=lv[l]*(channels?channels[li[l]]:1.);if(a<=0)continue;
    for(uint64_t r=rp[k];r<rp[k+1];r++) {
     double b=rv[r]*(channels?channels[ri[r]]:1.);if(b<=0||blocks[li[l]]==blocks[ri[r]])continue;
     keys.insert(uint64_t(std::min(li[l],ri[r]))*detectors+std::max(li[l],ri[r]));used=true;
     if(keys.size()>capacity)return 2; // Caller splits this batch; no dropped support.
    }
   }
   *active+=used;
  }
  *count=keys.size();std::copy(keys.begin(),keys.end(),output);return 0;
 }catch(const std::exception& e){std::snprintf(error,error_size,"%s",e.what());return 1;}
}
