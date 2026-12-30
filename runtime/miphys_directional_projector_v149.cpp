// Exact sampled directional projector. Float64; no fast-math, pruning or quantization.
// The immutable v146 response/index cache is an input, not regenerated here.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <limits>

struct Index { std::unordered_map<uint64_t,int64_t> row; };
struct Frame {
 int64_t rays,detectors,nx,ny,nz,start,stop,factor,bins,begin,end;
 double scale,sigma;
 const uint64_t *lptr,*rptr;
 const uint32_t *lid,*rid;
 const double *lp,*rp;
 const int64_t *blocks;
 const double *channels,*a,*b,*weight,*enter,*leave,*trans,*low,*high,*edges;
 const double *image,*values,*backvalues,*tofedges;
 double *projection,*back;
 uint8_t *active;
 uint64_t *counts;
};
struct Outcome {int64_t row; double p; bool reverse;};
struct Segment {int64_t col; double w,delay;};
static void message(char* out,int n,const std::exception& e){std::snprintf(out,n,"%s",e.what());}
extern "C" size_t projector_frame_size(){return sizeof(Frame);}
extern "C" void* projector_index(const uint64_t* keys,const int64_t* rows,uint64_t count,char* error,int n){
 try {auto idx=new Index();try{idx->row.reserve(count);for(uint64_t i=0;i<count;i++){if(i&&keys[i]<=keys[i-1])throw std::runtime_error("Unsorted directional pair index");idx->row.emplace(keys[i],rows?rows[i]:int64_t(i));}}catch(...){delete idx;throw;}return idx;}
 catch(const std::exception& e){message(error,n,e);return nullptr;}
}
extern "C" void projector_index_free(void* ptr){delete static_cast<Index*>(ptr);}
static double channel(const Frame& f,uint32_t id){if(id>=uint64_t(f.detectors))throw std::runtime_error("Directional detector index out of bounds");return f.channels?f.channels[id]:1.;}
static void outcomes(const Frame& f,const Index& idx,int64_t k,std::vector<Outcome>& out,bool first=false){
 out.clear();
 for(uint64_t l=f.lptr[k];l<f.lptr[k+1];l++){
  uint32_t li=f.lid[l];double lp=f.lp[l]*channel(f,li);if(lp<=0)continue;
  for(uint64_t r=f.rptr[k];r<f.rptr[k+1];r++){
   uint32_t ri=f.rid[r];double rp=f.rp[r]*channel(f,ri);if(rp<=0||f.blocks[li]==f.blocks[ri])continue;
   auto found=idx.row.find(uint64_t(std::min(li,ri))*uint64_t(f.detectors)+std::max(li,ri));
   if(found==idx.row.end())throw std::runtime_error("Regenerated measured pair missing from compact index");
   double p=lp*rp;if(!std::isfinite(p)||p<0)throw std::runtime_error("Invalid directional response probability");
   if(found->second>=0){out.push_back({found->second,p,li>ri});if(first)return;}
  }
 }
}
extern "C" int projector_active(void* ptr,Frame* f,char* error,int n){
 try {auto& idx=*static_cast<Index*>(ptr);std::vector<Outcome> out;
  for(int64_t k=f->begin;k<f->end;k++){f->active[k]=0;if(f->weight[k]<=0)continue;outcomes(*f,idx,k,out,true);f->active[k]=!out.empty();}return 0;
 }catch(const std::exception& e){message(error,n,e);return 1;}
}
static double cdf(double x){return .5*std::erfc(-x/std::sqrt(2.));}
static double probability(double mean,double lo,double hi,double sigma){
 double a=(lo-mean)/sigma,b=(hi-mean)/sigma;
 return std::max(0.,a>=0?cdf(-a)-cdf(-b):cdf(b)-cdf(a));
}
static void apply(const Frame& f,const std::vector<Outcome>& out,const std::vector<Segment>& seg){
 if(f.bins==1){
  double value=0.,adjoint=0.;
  if(f.projection)for(const auto& s:seg)value+=s.w*f.image[s.col];
  const double* y=f.projection?f.backvalues:f.values;
  for(const auto& o:out){if(f.projection)f.projection[o.row]+=o.p*value;if(f.back)adjoint+=o.p*(y?y[o.row]:1.);}
  if(f.back)for(const auto& s:seg)f.back[s.col]+=s.w*adjoint;
 }else{
  std::vector<double> q(seg.size()*f.bins),value(f.bins,0.),adjoint(f.bins,0.);
  for(size_t k=0;k<seg.size();k++)for(int64_t t=0;t<f.bins;t++){
   double p=probability(seg[k].delay,f.tofedges[t],f.tofedges[t+1],f.sigma);q[k*f.bins+t]=p;
   if(f.projection)value[t]+=(seg[k].w*f.image[seg[k].col])*p;
  }
  const double* y=f.projection?f.backvalues:f.values;
  for(const auto& o:out)for(int64_t t=0;t<f.bins;t++){
   int64_t measured=o.reverse?f.bins-1-t:t;int64_t pos=o.row*f.bins+measured;
   if(f.projection)f.projection[pos]+=o.p*value[t];
   if(f.back)adjoint[t]+=o.p*(y?y[pos]:1.);
  }
  if(f.back)for(size_t k=0;k<seg.size();k++){double v=0.;for(int64_t t=0;t<f.bins;t++)v+=q[k*f.bins+t]*adjoint[t];f.back[seg[k].col]+=seg[k].w*v;}
 }
}
extern "C" int projector_batch(void* ptr,Frame* f,char* error,int n){
 try {
  const auto& idx=*static_cast<Index*>(ptr);std::vector<Outcome> out;std::vector<double> cuts;std::vector<Segment> seg;
  cuts.reserve(f->nx+f->ny+f->nz+2);seg.reserve(f->nx+f->ny+f->nz+1);
  const int64_t dims[3]={f->nx,f->ny,f->nz},plane=f->nx*f->ny;
  double spacing[3];for(int j=0;j<3;j++)spacing[j]=(f->high[j]-f->low[j])/dims[j];
  for(int64_t k=f->begin;k<f->end;k++){
   if(!f->active[k]||f->weight[k]<=0)continue;
   outcomes(*f,idx,k,out);if(out.empty())continue;
   const double* a=f->a+3*k;const double* b=f->b+3*k;double d[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]};
   double distance=std::sqrt(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]);
   cuts.clear();cuts.push_back(f->enter[k]);
   // Each axis already supplies sorted crossings. Merge the three streams
   // instead of sorting every plane together; retain the identical divisions.
   int64_t offset[3]={0,dims[0]-1,dims[0]+dims[1]-2},cursor[3],step[3];
   double next[3];
   auto advance=[&](int ax){
    next[ax]=std::numeric_limits<double>::infinity();
    if(d[ax]==0)return;
    while(cursor[ax]>=0&&cursor[ax]<dims[ax]-1){
     double t=(f->edges[offset[ax]+cursor[ax]]-a[ax])/d[ax];cursor[ax]+=step[ax];
     if(t>=f->leave[k])return;
     if(t>f->enter[k]){next[ax]=t;return;}
    }
   };
   for(int ax=0;ax<3;ax++){step[ax]=d[ax]>0?1:-1;cursor[ax]=d[ax]>0?0:dims[ax]-2;advance(ax);}
   while(true){int ax=next[0]<=next[1]?0:1;if(next[2]<next[ax])ax=2;if(!std::isfinite(next[ax]))break;cuts.push_back(next[ax]);advance(ax);}
   cuts.push_back(f->leave[k]);seg.clear();
   for(size_t j=0;j+1<cuts.size();j++){
    double left=cuts[j],right=cuts[j+1];if(!(right>left))continue;
    double mid=(left+right)/2.;int64_t q[3];
    for(int ax=0;ax<3;ax++)q[ax]=std::clamp(int64_t(std::floor((a[ax]+mid*d[ax]-f->low[ax])/spacing[ax])),int64_t(0),dims[ax]-1);
    if(q[2]<f->start||q[2]>=f->stop)continue;
    double geometric=((right-left)*distance)*f->weight[k];
    if(!std::isfinite(geometric)||geometric<0||geometric>1+1e-10)throw std::runtime_error("Invalid regenerated ray probability; refine detector quadrature");
    double weight=(geometric*f->scale)*f->trans[k];
    int64_t col=((q[2]-f->start)/f->factor)*plane+q[1]*f->nx+q[0];
    seg.push_back({col,weight,(2*mid-1)*distance/.299792458});
   }
   if(seg.empty())continue;
   apply(*f,out,seg);f->counts[0]++;f->counts[1]+=seg.size();f->counts[2]+=out.size();
  }return 0;
 }catch(const std::exception& e){message(error,n,e);return 1;}
}
// Older packed and material-angular formats retain their exact sample generator.
// Their FP/BP accumulation is still compiled, and fused calls traverse it once.
extern "C" int projector_record(Frame* f,int64_t nr,int64_t nv,const int64_t* row,const double* p,const uint8_t* reverse,const int64_t* col,const double* w,const double* delay,char* error,int n){
 try{std::vector<Outcome> out;std::vector<Segment> seg;out.reserve(nr);seg.reserve(nv);
  for(int64_t i=0;i<nr;i++)out.push_back({row[i],p[i],reverse[i]!=0});
  for(int64_t i=0;i<nv;i++)seg.push_back({col[i],w[i],delay?delay[i]:0.});
  apply(*f,out,seg);return 0;
 }catch(const std::exception& e){message(error,n,e);return 1;}
}
