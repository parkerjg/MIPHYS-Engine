// Fold CORRELATED entrance samples into incident-pair -> measured-pair FP64 response.
// Keys retain canonical pair AND endpoint reversal for post-projection TOF.
// Geometry/voxels are never accessed. No pruning or probability renormalization.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>
extern "C" int fold290(int pairs, int samples, uint64_t detectors, uint64_t capacity,
 const uint64_t* lp,const uint32_t* li,const double* lv,
 const uint64_t* rp,const uint32_t* ri,const double* rv,
 const double* weights,const int64_t* blocks,
 uint64_t* ptr,uint64_t* keys,double* values,double* accepted,double* sameface,
 char* error,int error_size) {
 try {
  uint64_t used=0;ptr[0]=0;
  std::vector<std::pair<uint64_t,double>> row;
  for(int p=0;p<pairs;p++) {
   row.clear();accepted[p]=sameface[p]=0.;
   for(int s=0;s<samples;s++) {
    int k=p*samples+s;const double w=weights[s];
    for(uint64_t a=lp[k];a<lp[k+1];a++)for(uint64_t b=rp[k];b<rp[k+1];b++) {
     if(li[a]>=detectors||ri[b]>=detectors)throw std::runtime_error("Measured detector out of bounds");
     const double v=(w*lv[a])*rv[b];
     if(!std::isfinite(v)||v<0)throw std::runtime_error("Invalid response probability");
     if(v==0)continue;
     accepted[p]+=v;
     if(blocks[li[a]]==blocks[ri[b]]){sameface[p]+=v;continue;}
     if(row.size()>=capacity)return 2;
     const uint64_t lo=std::min(li[a],ri[b]),hi=std::max(li[a],ri[b]);
     row.emplace_back(2*(lo*detectors+hi)+(li[a]>ri[b]?1:0),v);
    }
   }
   if(accepted[p]>1+1e-10)throw std::runtime_error("Pair response creates probability");
   // Stable order retains the original sample/outcome order within equal keys.
   std::stable_sort(row.begin(),row.end(),[](const auto& a,const auto& b){return a.first<b.first;});
   for(size_t a=0;a<row.size();) {
    uint64_t key=row[a].first;double v=0.;
    do{v+=row[a++].second;}while(a<row.size()&&row[a].first==key);
    if(used>=capacity)return 2;
    keys[used]=key;values[used++]=v;
   }
   ptr[p+1]=used;
  }
  return 0;
 }catch(const std::exception& e){std::snprintf(error,error_size,"%s",e.what());return 1;}
}
