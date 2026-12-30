// Exact existing MC interpolation basis + streamed FP64 Siddon, CPU v234.
// No fitted response, per-ray pair expansion or fast-math. v273 accepts
// lossless, source-independent timing tables from bounded disk-cache frames.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <exception>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
extern "C" int native_threads272(int count){
#ifdef _OPENMP
 if(count<1||count>1024)return 0;omp_set_dynamic(0);omp_set_num_threads(count);return count;
#else
 return 1;
#endif
}
struct Config234 {int64_t detectors,rows,nx,ny,nz,start,stop,factor,subsets,nf,nt,tz,grid,np,na,cells,entries;double scale,low[3],high[3];};
struct Table234 {const uint64_t* ptr;const int32_t* delta;const double* prob;const int64_t* blocks;const double* channels;const uint64_t* keys;const int32_t* labels;const double* edges;};
struct Recipe234 {int64_t rays;const double *a,*b,*weight,*enter,*leave,*trans,*lcoord,*rcoord;const uint64_t *ltag,*rtag;};
static thread_local std::string error234;
static double now234(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
static void need234(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
constexpr uint64_t ROUTING_CAP=128ULL<<20,PLAN_CAP=128ULL<<20;
struct Window234{uint64_t offset=0;uint32_t first=UINT32_MAX,last=0;bool dense=false;};
struct Context234{
 Config234 c;Table234 t;std::vector<Window234> windows;std::vector<int32_t> dense;std::vector<int64_t> zoffset,yoffset;bool packed=false;uint64_t owned=0;double setup=0;
 int32_t lookup(uint32_t a,uint32_t b)const{
  uint32_t lo=std::min(a,b),hi=std::max(a,b);const auto& w=windows[lo];
  if(w.first==UINT32_MAX||hi<w.first||hi>w.last)return -1;
  if(w.dense){int32_t v=dense[w.offset+hi-w.first];return v<0?v:packed?v>>3:v;}
  uint64_t key=uint64_t(lo)*c.detectors+hi;auto p=std::lower_bound(t.keys,t.keys+c.rows,key);return p!=t.keys+c.rows&&*p==key?int32_t(p-t.keys):-1;
 }
};
struct Endpoint234{std::vector<uint32_t> ids;std::vector<double> basis;std::array<int,4> pi{},side{};int count=0;uint32_t low=UINT32_MAX,high=0;std::vector<int64_t> blocks;};
struct Pair234{uint64_t a,b;bool operator==(const Pair234& o)const{return a==o.a&&b==o.b;}};
struct Hash234{size_t operator()(const Pair234& p)const{uint64_t x=p.a^(p.b+0x9e3779b97f4a7c15ULL+(p.a<<6)+(p.a>>2));x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;return x;}};
struct Group234{size_t l,r;std::vector<int32_t> rays,map;uint16_t subsetMask=0;bool disjointEndpoints=false;};
struct Plan234{
 Context234* context;Recipe234 d;std::vector<Endpoint234> endpoints;std::vector<Group234> groups;std::vector<double> alpha,beta;
 const uint64_t* tofPtr=nullptr;const double* tofData=nullptr;int64_t tofBins=0;double tofSigma=0;std::vector<double> tofEdges;uint64_t tofComputed=0,tofUsed=0;
 bool fastTrace=true;uint64_t segments=0,fallbacks=0,batchedPairs=0,scalarPairs=0;uint64_t bytes=0,pairs=0;double preparation[2]={0,0},last[3]={0,0,0};
 void charge(uint64_t n){need234(n<=PLAN_CAP-bytes,"Native plan exceeds 128 MiB");bytes+=n;}
};
static Endpoint234 endpoint234(Plan234& p,uint64_t tag){
 const auto& c=p.context->c;const auto& t=p.context->t;Endpoint234 out;
 uint32_t index=uint32_t(tag);int f=index/(c.nt*c.tz),z=index%c.tz,tt=(index/c.tz)%c.nt,u=(tag>>32)&15,v=(tag>>36)&15,ip=((tag>>40)&255)+1,lo=(tag>>48)&255,hi=(tag>>56)&255;
 need234(index<c.detectors&&u<c.grid&&v<c.grid&&ip<c.np&&lo<c.na&&hi<c.na,"Invalid exact MC recipe tag");
 std::unordered_map<uint32_t,size_t> ordered;std::array<std::vector<std::pair<uint32_t,double>>,4> cells;
 for(int level=0;level<2;level++)for(int side=0;side<((ip-1+level)==0?1:2);side++){
  int pi=ip-1+level,ai=side?hi:lo,k=out.count++;out.pi[k]=level;out.side[k]=pi==0?-1:side;
  uint64_t cell=(((uint64_t(tt)*c.tz+z)*c.grid+u)*c.grid+v)*(1+(c.np-1)*c.na)+(pi==0?0:1+(pi-1)*c.na+ai);
  need234(cell<uint64_t(c.cells),"MC cell outside table");
  for(uint64_t j=t.ptr[cell];j<t.ptr[cell+1];j++){
   int df=t.delta[3*j],dt=t.delta[3*j+1],dz=t.delta[3*j+2];int face=(f+df)%c.nf;if(face<0)face+=c.nf;
   int64_t dest=int64_t(face)*c.nt*c.tz+(tt+dt)*c.tz+z+dz;need234(dest>=0&&dest<c.detectors,"MC destination outside scanner");
   uint32_t id=dest;if(!ordered.count(id)){ordered[id]=out.ids.size();out.ids.push_back(id);}cells[k].push_back({id,t.prob[j]});
  }
 }
 p.charge(out.ids.size()*(4+32)+1024);out.basis.assign(4*out.ids.size(),0.);
 // Preserve each cell's original duplicate-entry addition order before channels.
 for(int k=0;k<out.count;k++){
  for(auto e:cells[k])out.basis[k*out.ids.size()+ordered[e.first]]+=e.second;
  for(size_t j=0;j<out.ids.size();j++)out.basis[k*out.ids.size()+j]*=t.channels?t.channels[out.ids[j]]:1.;
 }
 for(auto id:out.ids){out.low=std::min(out.low,id);out.high=std::max(out.high,id);out.blocks.push_back(t.blocks[id]);}
 std::sort(out.blocks.begin(),out.blocks.end());out.blocks.erase(std::unique(out.blocks.begin(),out.blocks.end()),out.blocks.end());p.charge(8*out.blocks.capacity());
 return out;
}
static void coefficients234(const Endpoint234& e,const double* coord,double* out){
 need234(std::isfinite(coord[0])&&std::isfinite(coord[1])&&coord[0]>=0&&coord[0]<=1&&coord[1]>=0&&coord[1]<=1,"Invalid interpolation coordinate");
 for(int k=0;k<e.count;k++)out[k]=(e.pi[k]?coord[0]:1-coord[0])*(e.side[k]<0?1.:e.side[k]?coord[1]:1-coord[1]);
}
extern "C" const char* native_error234(){return error234.c_str();}
extern "C" size_t native_config_size234(){return sizeof(Config234);}
extern "C" size_t native_table_size234(){return sizeof(Table234);}
extern "C" size_t native_recipe_size234(){return sizeof(Recipe234);}
extern "C" void* native_context234(const Config234* cfg,const Table234* table){
 try{
  double start=now234();auto p=std::make_unique<Context234>();p->c=*cfg;p->t=*table;const auto& c=p->c;const auto& t=p->t;
  need234(c.detectors>0&&c.detectors<=1000000&&c.rows>0&&c.rows<INT32_MAX&&c.nf*c.nt*c.tz==c.detectors,"Invalid scanner/index dimensions");
  need234(c.nx>0&&c.ny>0&&c.nz>0&&c.start>=0&&c.stop<=c.nz&&c.stop>c.start&&c.factor>0&&(c.stop-c.start)%c.factor==0&&c.subsets>0&&c.subsets<=8,"Invalid grid/subsets");
  need234(c.grid>0&&c.grid<=16&&c.np>=2&&c.np<=256&&c.na>0&&c.na<=256&&c.cells==c.nt*c.tz*c.grid*c.grid*(1+(c.np-1)*c.na),"Invalid MC table dimensions");
  need234(std::isfinite(c.scale)&&c.scale>0&&t.ptr[0]==0&&t.ptr[c.cells]==uint64_t(c.entries),"Invalid table/voxel scale");
  for(int j=0;j<3;j++)need234(std::isfinite(c.low[j])&&std::isfinite(c.high[j])&&c.high[j]>c.low[j],"Invalid physical FOV");
  for(int64_t i=0;i<c.cells;i++)need234(t.ptr[i]<=t.ptr[i+1],"Nonmonotone MC table");
  for(int64_t i=0;i<c.entries;i++)need234(std::isfinite(t.prob[i])&&t.prob[i]>=0,"Invalid MC probability");
  for(int64_t i=0;i<c.detectors;i++)if(t.channels)need234(std::isfinite(t.channels[i])&&t.channels[i]>=0,"Invalid channel weights");
  p->windows.resize(c.detectors);p->owned=c.detectors*sizeof(Window234)+8*(uint64_t(c.ny)+c.nz);need234(p->owned<=ROUTING_CAP,"Routing metadata too large");
  p->zoffset.assign(c.nz,0);p->yoffset.resize(c.ny);
  for(int64_t z=c.start;z<c.stop;z++)p->zoffset[z]=((z-c.start)/c.factor)*c.nx*c.ny;
  for(int64_t y=0;y<c.ny;y++)p->yoffset[y]=y*c.nx;
  for(int64_t i=0;i<c.rows;i++){
   uint64_t key=t.keys[i],lo=key/c.detectors,hi=key%c.detectors;
   need234(lo<uint64_t(c.detectors)&&hi>lo&&(!i||key>t.keys[i-1])&&t.labels[i]>=0&&t.labels[i]<c.subsets,"Invalid sorted pair index/labels");
   auto& w=p->windows[lo];w.first=std::min(w.first,uint32_t(hi));w.last=std::max(w.last,uint32_t(hi));
  }
  uint64_t count=0;
  for(auto& w:p->windows)if(w.first!=UINT32_MAX){uint64_t n=uint64_t(w.last)-w.first+1;if(n*4<=ROUTING_CAP-p->owned){w.dense=true;w.offset=count;count+=n;p->owned+=4*n;}}
  p->dense.assign(count,-1);p->packed=c.rows<(int64_t(1)<<28);
  for(int64_t i=0;i<c.rows;i++){const auto& w=p->windows[t.keys[i]/c.detectors];if(w.dense)p->dense[w.offset+t.keys[i]%c.detectors-w.first]=p->packed?int32_t((uint32_t(i)<<3)|uint32_t(t.labels[i])):int32_t(i);}
  p->setup=now234()-start;return p.release();
 }catch(const std::exception& e){error234=e.what();return nullptr;}
}
extern "C" void native_context_free234(void* p){delete (Context234*)p;}
extern "C" void native_context_stats234(void* p,double* seconds,uint64_t* bytes){auto& x=*(Context234*)p;*seconds=x.setup;*bytes=x.owned;}
extern "C" void* native_plan_mode234(void* context,const Recipe234* recipe,int batched){
 try{
  double start=now234();auto p=std::make_unique<Plan234>();p->context=(Context234*)context;p->d=*recipe;const auto& d=p->d;const auto& c=p->context->c;const auto& t=p->context->t;
  need234(d.rays>0&&d.rays<=32768,"Invalid bounded ray count");p->charge(16*1024*1024+d.rays*(64+128));p->alpha.assign(d.rays*4,0.);p->beta.assign(d.rays*4,0.);
  std::unordered_map<uint64_t,size_t> endpoints;std::unordered_map<Pair234,size_t,Hash234> groups;
  for(int64_t k=0;k<d.rays;k++){
   need234(std::isfinite(d.weight[k])&&d.weight[k]>=0&&std::isfinite(d.trans[k])&&d.trans[k]>=0&&d.trans[k]<=1&&std::isfinite(d.enter[k])&&std::isfinite(d.leave[k])&&d.enter[k]<=d.leave[k],"Invalid physical ray factors");
   for(int j=0;j<3;j++)need234(std::isfinite(d.a[3*k+j])&&std::isfinite(d.b[3*k+j]),"Nonfinite physical endpoint");
   size_t ids[2];uint64_t tags[2]={d.ltag[k],d.rtag[k]};
   for(int s=0;s<2;s++){auto hit=endpoints.find(tags[s]);if(hit==endpoints.end()){size_t id=p->endpoints.size();p->endpoints.push_back(endpoint234(*p,tags[s]));endpoints.emplace(tags[s],id);ids[s]=id;}else ids[s]=hit->second;}
   coefficients234(p->endpoints[ids[0]],d.lcoord+2*k,p->alpha.data()+4*k);coefficients234(p->endpoints[ids[1]],d.rcoord+2*k,p->beta.data()+4*k);
   Pair234 key{tags[0],tags[1]};auto hit=groups.find(key);size_t g;
   if(hit==groups.end()){g=p->groups.size();groups[key]=g;p->groups.push_back(Group234{ids[0],ids[1],{}, {}});p->charge(1024);}else g=hit->second;
   p->groups[g].rays.push_back(k);
  }
  p->preparation[0]=now234()-start;start=now234();
  for(auto& g:p->groups){auto& l=p->endpoints[g.l];auto& r=p->endpoints[g.r];size_t nl=l.ids.size(),nr=r.ids.size();
   uint64_t pairs=uint64_t(nl)*nr;need234(pairs<=16000000-p->pairs,"Native pair plan exceeds 16 million entries");p->pairs+=pairs;p->charge(pairs*4);g.map.assign(pairs,-1);
   auto missing=[&](size_t i,size_t j){for(auto k:g.rays){if(d.weight[k]<=0)continue;double a=0,b=0;for(int z=0;z<4;z++){a+=p->alpha[4*k+z]*l.basis[z*nl+i];b+=p->beta[4*k+z]*r.basis[z*nr+j];}need234(!(a>0&&b>0),"Positive pair missing from saved index");}};
   auto scalar=[&](size_t i,size_t j){
    if(t.blocks[l.ids[i]]==t.blocks[r.ids[j]])return;
    p->scalarPairs++;int row=p->context->lookup(l.ids[i],r.ids[j]);g.map[i*nr+j]=row;
    if(row>=0)g.subsetMask|=uint16_t(1)<<t.labels[row];else missing(i,j);
   };
   bool disjoint=true;for(auto block:l.blocks)if(std::binary_search(r.blocks.begin(),r.blocks.end(),block)){disjoint=false;break;}
   g.disjointEndpoints=disjoint;
   bool leftLow=l.high<r.low,rightLow=r.high<l.low;
   if(batched&&p->context->packed&&nl&&nr&&disjoint&&(leftLow||rightLow)){
    const auto& low=leftLow?l:r;const auto& high=leftLow?r:l;
    for(size_t u=0;u<low.ids.size();u++){
     const auto& w=p->context->windows[low.ids[u]];
     if(w.dense&&high.low>=w.first&&high.high<=w.last){
      const int32_t* rowbase=p->context->dense.data()+w.offset;p->batchedPairs+=high.ids.size();
      for(size_t v=0;v<high.ids.size();v++){
       size_t i=leftLow?u:v,j=leftLow?v:u;int32_t code=rowbase[high.ids[v]-w.first];
       if(code>=0){g.map[i*nr+j]=code>>3;g.subsetMask|=uint16_t(1)<<(code&7);}else missing(i,j);
      }
     }else for(size_t v=0;v<high.ids.size();v++)scalar(leftLow?u:v,leftLow?v:u);
    }
   }else for(size_t i=0;i<nl;i++)for(size_t j=0;j<nr;j++)scalar(i,j);
  }
  p->preparation[1]=now234()-start;return p.release();
 }catch(const std::exception& e){error234=e.what();return nullptr;}
}
extern "C" void* native_plan234(void* context,const Recipe234* recipe){return native_plan_mode234(context,recipe,1);}
extern "C" void native_routing_stats234(void* plan,uint64_t* counts){auto& p=*(Plan234*)plan;counts[0]=p.batchedPairs;counts[1]=p.scalarPairs;}
extern "C" void native_plan_free234(void* p){delete (Plan234*)p;}
static double trace234(const Plan234& p,int k,const double* image,double ray,double* back){
 const auto& c=p.context->c;const auto& d=p.d;const auto& t=p.context->t;
 if(d.weight[k]<=0)return 0.;const double* a=d.a+3*k;const double* b=d.b+3*k;double delta[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]};double distance=std::sqrt(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2]);
 int64_t dims[3]={c.nx,c.ny,c.nz},offset[3]={0,c.nx-1,c.nx+c.ny-2},cursor[3],step[3];double next[3],spacing[3];
 auto advance=[&](int ax){next[ax]=INFINITY;if(delta[ax]==0)return;while(cursor[ax]>=0&&cursor[ax]<dims[ax]-1){double value=(t.edges[offset[ax]+cursor[ax]]-a[ax])/delta[ax];cursor[ax]+=step[ax];if(value>=d.leave[k])return;if(value>d.enter[k]){next[ax]=value;return;}}};
 for(int ax=0;ax<3;ax++){
  spacing[ax]=(c.high[ax]-c.low[ax])/dims[ax];step[ax]=delta[ax]>0?1:-1;int64_t lo=0,hi=dims[ax]-1;
  if(delta[ax]!=0)while(lo<hi){int64_t m=lo+(hi-lo)/2,idx=step[ax]>0?m:dims[ax]-2-m;double v=(t.edges[offset[ax]+idx]-a[ax])/delta[ax];if(v<=d.enter[k])lo=m+1;else hi=m;}
  cursor[ax]=step[ax]>0?lo:dims[ax]-2-lo;advance(ax);
 }
 double left=d.enter[k],sum=0.;
 while(true){int ax=next[0]<=next[1]?0:1;if(next[2]<next[ax])ax=2;bool last=!std::isfinite(next[ax]);double right=last?d.leave[k]:next[ax];
  if(right>left){double mid=(left+right)/2.;int64_t q[3];for(int j=0;j<3;j++)q[j]=std::clamp(int64_t(std::floor((a[j]+mid*delta[j]-c.low[j])/spacing[j])),int64_t(0),dims[j]-1);
   if(q[2]>=c.start&&q[2]<c.stop){double geometric=((right-left)*distance)*d.weight[k];need234(std::isfinite(geometric)&&geometric>=0&&geometric<=1+1e-10,"Invalid regenerated ray probability");double w=(geometric*c.scale)*d.trans[k];int64_t col=((q[2]-c.start)/c.factor)*c.nx*c.ny+q[1]*c.nx+q[0];if(image)sum+=w*image[col];else back[col]+=w*ray;}
  }
  if(last)break;left=right;advance(ax);
 }
 return sum;
}

// Same crossing times, segment weights and summation order as trace234.
// Track voxel indices at crossings. Extremely short/ill-conditioned segments
// use the original midpoint calculation, including its floating-point rounding.
static double walk234(Plan234& p,int k,const double* image,double ray,double* back){
 if(!p.fastTrace)return trace234(p,k,image,ray,back);
 const auto& c=p.context->c;const auto& d=p.d;const auto& t=p.context->t;
 if(d.weight[k]<=0)return 0.;const double* a=d.a+3*k;const double* b=d.b+3*k;
 double delta[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]},distance=std::sqrt(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2]);
 int64_t dims[3]={c.nx,c.ny,c.nz},offset[3]={0,c.nx-1,c.nx+c.ny-2},cursor[3],step[3],voxel[3];double next[3],spacing[3],guard=0.;
 auto advance=[&](int ax){next[ax]=INFINITY;if(delta[ax]==0)return;while(cursor[ax]>=0&&cursor[ax]<dims[ax]-1){double value=(t.edges[offset[ax]+cursor[ax]]-a[ax])/delta[ax];cursor[ax]+=step[ax];if(value>=d.leave[k])return;if(value>d.enter[k]){next[ax]=value;return;}}};
 for(int ax=0;ax<3;ax++){
  spacing[ax]=(c.high[ax]-c.low[ax])/dims[ax];step[ax]=delta[ax]>0?1:-1;int64_t lo=0,hi=dims[ax]-1;
  if(delta[ax]!=0){
   while(lo<hi){int64_t m=lo+(hi-lo)/2,idx=step[ax]>0?m:dims[ax]-2-m;double v=(t.edges[offset[ax]+idx]-a[ax])/delta[ax];if(v<=d.enter[k])lo=m+1;else hi=m;}
   voxel[ax]=step[ax]>0?lo:dims[ax]-1-lo;
   double magnitude=std::abs(a[ax])+std::max(std::abs(d.enter[k]),std::abs(d.leave[k]))*std::abs(delta[ax])+std::abs(c.low[ax])+std::abs(c.high[ax])+1.;
   double uncertainty=128.*std::numeric_limits<double>::epsilon()*magnitude/std::abs(delta[ax]);
   guard=std::max(guard,uncertainty);
   if(!std::isfinite(uncertainty)||!std::isfinite(spacing[ax])||spacing[ax]<1e-150)guard=INFINITY;
  }else voxel[ax]=std::clamp(int64_t(std::floor((a[ax]-c.low[ax])/spacing[ax])),int64_t(0),dims[ax]-1);
  cursor[ax]=step[ax]>0?lo:dims[ax]-2-lo;advance(ax);
 }
 double left=d.enter[k],sum=0.;
 while(true){int ax=next[0]<=next[1]?0:1;if(next[2]<next[ax])ax=2;bool last=!std::isfinite(next[ax]);double right=last?d.leave[k]:next[ax];
  if(right>left){p.segments++;int64_t q[3]={voxel[0],voxel[1],voxel[2]};
   if(right-left<=2.*guard){p.fallbacks++;double mid=(left+right)/2.;for(int j=0;j<3;j++)q[j]=std::clamp(int64_t(std::floor((a[j]+mid*delta[j]-c.low[j])/spacing[j])),int64_t(0),dims[j]-1);}
   if(q[2]>=c.start&&q[2]<c.stop){double geometric=((right-left)*distance)*d.weight[k];need234(std::isfinite(geometric)&&geometric>=0&&geometric<=1+1e-10,"Invalid regenerated ray probability");double w=(geometric*c.scale)*d.trans[k];int64_t col=p.context->zoffset[q[2]]+p.context->yoffset[q[1]]+q[0];if(image)sum+=w*image[col];else back[col]+=w*ray;}
  }
  if(last)break;left=right;voxel[ax]+=step[ax];advance(ax);
 }
 return sum;
}
extern "C" void native_trace_mode234(void* plan,int fast){((Plan234*)plan)->fastTrace=fast!=0;}
extern "C" void native_trace_stats234(void* plan,uint64_t* counts){auto& p=*(Plan234*)plan;counts[0]=p.segments;counts[1]=p.fallbacks;}
extern "C" int native_apply_into234(void* plan,int mode,int subset,const double* input,double* output,int accumulate){
 try{
  double begin=now234();auto& p=*(Plan234*)plan;const auto& c=p.context->c;const auto& t=p.context->t;need234((mode==0||mode==1)&&subset>=-1&&subset<c.subsets,"Invalid direction/subset");
  p.last[0]=p.last[1]=0.;p.segments=p.fallbacks=0;if(!accumulate)std::fill(output,output+(mode==0?c.rows:c.nx*c.ny*((c.stop-c.start)/c.factor)),0.);
  for(const auto& g:p.groups){if(subset<0?!g.subsetMask:!(g.subsetMask&(uint16_t(1)<<subset)))continue;
   const auto& l=p.endpoints[g.l];const auto& r=p.endpoints[g.r];size_t nl=l.ids.size(),nr=r.ids.size();std::array<double,16> core{};std::vector<double> mix(4*nr,0.);
   if(mode==0){
    double start=now234();std::vector<double> rays(g.rays.size());for(size_t z=0;z<g.rays.size();z++)rays[z]=walk234(p,g.rays[z],input,0,nullptr);p.last[0]+=now234()-start;start=now234();
    for(size_t z=0;z<g.rays.size();z++){int k=g.rays[z];for(int a=0;a<4;a++)for(int b=0;b<4;b++)core[4*a+b]+=p.alpha[4*k+a]*(p.beta[4*k+b]*rays[z]);}
    for(int a=0;a<4;a++)for(size_t j=0;j<nr;j++)for(int b=0;b<4;b++)mix[a*nr+j]+=core[4*a+b]*r.basis[b*nr+j];
    for(size_t i=0;i<nl;i++)for(size_t j=0;j<nr;j++){int row=g.map[i*nr+j];if(row<0||(subset>=0&&t.labels[row]!=subset))continue;double sum=0.;for(int a=0;a<4;a++)sum+=l.basis[a*nl+i]*mix[a*nr+j];output[row]+=sum;}p.last[1]+=now234()-start;
   }else{
    double start=now234();for(size_t i=0;i<nl;i++)for(size_t j=0;j<nr;j++){int row=g.map[i*nr+j];if(row<0||(subset>=0&&t.labels[row]!=subset))continue;double y=input[row];for(int a=0;a<4;a++)mix[a*nr+j]+=l.basis[a*nl+i]*y;}
    for(int a=0;a<4;a++)for(int b=0;b<4;b++)for(size_t j=0;j<nr;j++)core[a*4+b]+=mix[a*nr+j]*r.basis[b*nr+j];
    std::vector<double> rays(g.rays.size());for(size_t z=0;z<g.rays.size();z++){int k=g.rays[z];double sum=0.;for(int a=0;a<4;a++)for(int b=0;b<4;b++)sum+=p.alpha[4*k+a]*core[a*4+b]*p.beta[4*k+b];rays[z]=sum;}p.last[1]+=now234()-start;start=now234();
    for(size_t z=0;z<g.rays.size();z++)if(rays[z]!=0.)walk234(p,g.rays[z],nullptr,rays[z],output);p.last[0]+=now234()-start;
   }
  }
  p.last[2]=now234()-begin;return 0;
 }catch(const std::exception& e){error234=e.what();return 1;}
}
extern "C" void native_stats234(void* plan,double* seconds,uint64_t* counts){auto& p=*(Plan234*)plan;seconds[0]=p.preparation[0];seconds[1]=p.preparation[1];std::copy(p.last,p.last+3,seconds+2);counts[0]=p.bytes;counts[1]=p.groups.size();counts[2]=p.endpoints.size();counts[3]=p.pairs;}

extern "C" int native_apply234(void* plan,int mode,int subset,const double* input,double* output){return native_apply_into234(plan,mode,subset,input,output,0);}

// v257: shared scalar/TOF application, including fused acquisition sensitivity.
template<class Visit> static void visit257(Plan234& p,int k,Visit visit,uint64_t& segments,uint64_t& fallbacks,bool geometryOnly=false){
 const auto& c=p.context->c;const auto& d=p.d;const auto& t=p.context->t;
 if(d.weight[k]<=0)return;const double* a=d.a+3*k;const double* b=d.b+3*k;
 double delta[3]={b[0]-a[0],b[1]-a[1],b[2]-a[2]},distance=std::sqrt(delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2]);
 int64_t dims[3]={c.nx,c.ny,c.nz},offset[3]={0,c.nx-1,c.nx+c.ny-2},cursor[3],step[3],voxel[3];double next[3],spacing[3],guard=0.;
 auto advance=[&](int ax){next[ax]=INFINITY;if(delta[ax]==0)return;while(cursor[ax]>=0&&cursor[ax]<dims[ax]-1){double value=(t.edges[offset[ax]+cursor[ax]]-a[ax])/delta[ax];cursor[ax]+=step[ax];if(value>=d.leave[k])return;if(value>d.enter[k]){next[ax]=value;return;}}};
 for(int ax=0;ax<3;ax++){
  spacing[ax]=(c.high[ax]-c.low[ax])/dims[ax];step[ax]=delta[ax]>0?1:-1;int64_t lo=0,hi=dims[ax]-1;
  if(delta[ax]!=0){
   while(lo<hi){int64_t m=lo+(hi-lo)/2,idx=step[ax]>0?m:dims[ax]-2-m;double v=(t.edges[offset[ax]+idx]-a[ax])/delta[ax];if(v<=d.enter[k])lo=m+1;else hi=m;}
   voxel[ax]=step[ax]>0?lo:dims[ax]-1-lo;
   double magnitude=std::abs(a[ax])+std::max(std::abs(d.enter[k]),std::abs(d.leave[k]))*std::abs(delta[ax])+std::abs(c.low[ax])+std::abs(c.high[ax])+1.;
   double uncertainty=128.*std::numeric_limits<double>::epsilon()*magnitude/std::abs(delta[ax]);
   guard=std::max(guard,uncertainty);
   if(!std::isfinite(uncertainty)||!std::isfinite(spacing[ax])||spacing[ax]<1e-150)guard=INFINITY;
  }else voxel[ax]=std::clamp(int64_t(std::floor((a[ax]-c.low[ax])/spacing[ax])),int64_t(0),dims[ax]-1);
  cursor[ax]=step[ax]>0?lo:dims[ax]-2-lo;advance(ax);
 }
 double left=d.enter[k];
 while(true){int ax=next[0]<=next[1]?0:1;if(next[2]<next[ax])ax=2;bool last=!std::isfinite(next[ax]);double right=last?d.leave[k]:next[ax];
  if(right>left){segments++;int64_t q[3]={voxel[0],voxel[1],voxel[2]};
   if(!p.fastTrace||right-left<=2.*guard){fallbacks++;double mid=(left+right)/2.;for(int j=0;j<3;j++)q[j]=std::clamp(int64_t(std::floor((a[j]+mid*delta[j]-c.low[j])/spacing[j])),int64_t(0),dims[j]-1);}
   if(q[2]>=c.start&&q[2]<c.stop){double geometric=((right-left)*distance)*d.weight[k];need234(std::isfinite(geometric)&&geometric>=0&&geometric<=1+1e-10,"Invalid regenerated ray probability");double w=(geometric*c.scale)*(geometryOnly?1.:d.trans[k]);int64_t col=p.context->zoffset[q[2]]+p.context->yoffset[q[1]]+q[0];visit(col,w,(2*((left+right)/2.)-1)*distance/.299792458);}
  }
  if(last)break;left=right;voxel[ax]+=step[ax];advance(ax);
 }
}
static double probability257(double mean,double lo,double hi,double sigma){
 auto cdf=[](double x){return .5*std::erfc(-x/std::sqrt(2.));};
 double a=(lo-mean)/sigma,b=(hi-mean)/sigma;
 return std::max(0.,a>=0?cdf(-a)-cdf(-b):cdf(b)-cdf(a));
}

// v273: lossless source-independent voxel timing kernels. Stored base weights
// exclude transmission; current attenuation and MC response are applied on use.
extern "C" int native_tof_count273(void* plan,uint64_t* ptr){try{
 auto& p=*(Plan234*)plan;std::exception_ptr error;ptr[0]=0;
 #pragma omp parallel for schedule(static)
 for(int64_t k=0;k<p.d.rays;k++){try{uint64_t n=0,s=0,f=0;visit257(p,k,[&](int64_t,double,double){n++;},s,f,true);ptr[k+1]=n;}catch(...){
  #pragma omp critical(miphys273error)
  {if(!error)error=std::current_exception();}
 }}
 if(error)std::rethrow_exception(error);
 for(int64_t k=0;k<p.d.rays;k++)ptr[k+1]+=ptr[k];return 0;
}catch(const std::exception& e){error234=e.what();return 1;}}
static void timing273(int64_t bins,const double* edges,double sigma){
 need234(bins>=3&&bins<=129&&edges&&std::isfinite(sigma)&&sigma>0&&edges[0]==-INFINITY&&edges[bins]==INFINITY,"Invalid cached TOF parameters");
 for(int64_t b=0;b<bins;b++)need234(edges[b]<edges[b+1],"Invalid cached TOF edges");
}
extern "C" int native_tof_build273(void* plan,int64_t bins,const double* edges,double sigma,const uint64_t* ptr,double* data,uint64_t size){try{
 auto& p=*(Plan234*)plan;timing273(bins,edges,sigma);need234(ptr&&data&&ptr[0]==0&&ptr[p.d.rays]==size&&size*(bins+2)*8<=(64ULL<<20),"Invalid bounded TOF workspace");
 for(int64_t k=0;k<p.d.rays;k++)need234(ptr[k]<=ptr[k+1],"Invalid TOF segment index");
 std::exception_ptr error;
 #pragma omp parallel for schedule(static)
 for(int64_t k=0;k<p.d.rays;k++){try{uint64_t j=ptr[k],s=0,f=0;
  visit257(p,k,[&](int64_t col,double w,double delay){need234(j<ptr[k+1],"TOF count changed");double* row=data+(j++)*(bins+2);row[0]=double(col);row[1]=w;for(int64_t b=0;b<bins;b++)row[b+2]=probability257(delay,edges[b],edges[b+1],sigma);},s,f,true);
  need234(j==ptr[k+1],"TOF count changed");
 }catch(...){
  #pragma omp critical(miphys273error)
  {if(!error)error=std::current_exception();}
 }}
 if(error)std::rethrow_exception(error);p.tofComputed+=size*bins;return 0;
}catch(const std::exception& e){error234=e.what();return 1;}}
extern "C" int native_tof_attach273(void* plan,int64_t bins,const double* edges,double sigma,const uint64_t* ptr,const double* data,uint64_t size){try{
 auto& p=*(Plan234*)plan;timing273(bins,edges,sigma);need234(ptr&&data&&ptr[0]==0&&ptr[p.d.rays]==size&&size*(bins+2)*8<=(64ULL<<20),"Invalid cached TOF workspace");
 for(int64_t k=0;k<p.d.rays;k++)need234(ptr[k]<=ptr[k+1],"Invalid cached TOF index");
 const auto& c=p.context->c;int64_t voxels=c.nx*c.ny*((c.stop-c.start)/c.factor);
 for(uint64_t j=0;j<size;j++){const double* row=data+j*(bins+2);need234(std::isfinite(row[0])&&row[0]>=0&&row[0]<voxels&&std::floor(row[0])==row[0]&&std::isfinite(row[1])&&row[1]>=0,"Invalid cached TOF geometry");double sum=0;for(int64_t b=0;b<bins;b++){double q=row[b+2];need234(std::isfinite(q)&&q>=0&&q<=1,"Invalid cached TOF probability");sum+=q;}need234(std::abs(sum-1.)<1e-12,"Cached TOF tails incomplete");}
 p.tofPtr=ptr;p.tofData=data;p.tofBins=bins;p.tofSigma=sigma;p.tofEdges.assign(edges,edges+bins+1);return 0;
}catch(const std::exception& e){error234=e.what();return 1;}}
extern "C" void native_tof_stats273(void* plan,uint64_t* counts){auto& p=*(Plan234*)plan;counts[0]=p.tofComputed;counts[1]=p.tofUsed;}

extern "C" int native_project257(void* plan,int mode,int subset,int64_t bins,int64_t rows,const int64_t* rowmap,const double* edges,double sigma,const double* image,const double* values,double* projection,double* back){
 try{
  double begin=now234();auto& p=*(Plan234*)plan;const auto& c=p.context->c;const auto& t=p.context->t;
  bool forward=mode!=1,transpose=mode!=0;std::exception_ptr workerError;
  need234(mode>=0&&mode<=2&&subset>=-1&&subset<c.subsets&&rows>=0&&rows<=c.rows,"Invalid shared projector mode/rows/subset");
  need234(bins>=1&&bins<=129&&rowmap&&(!forward||(image&&projection))&&(!transpose||back)&&(mode!=1||values),"Invalid shared projector buffers");
  if(bins>1){
   need234(edges&&std::isfinite(sigma)&&sigma>0&&edges[0]==-INFINITY&&edges[bins]==INFINITY,"Invalid TOF scale/tails");
   for(int64_t b=0;b<bins;b++)need234(edges[b]<edges[b+1],"Invalid TOF bin edges");
  }
  if(p.tofPtr)need234(bins==p.tofBins&&sigma==p.tofSigma&&edges&&std::equal(edges,edges+bins+1,p.tofEdges.begin()),"Cached timing settings changed");
  for(int64_t row=0;row<c.rows;row++)need234(rowmap[row]>=-1&&rowmap[row]<rows,"Invalid selected row destination");
  p.last[0]=p.last[1]=0.;p.segments=p.fallbacks=0;
  int threads274=1;
#ifdef _OPENMP
  if(mode==1 && bins==1 && std::any_of(p.groups.begin(),p.groups.end(),[](const auto& g){return g.rays.size()>=64;}))threads274=omp_get_max_threads();
#endif
  int64_t voxels274=c.nx*c.ny*((c.stop-c.start)/c.factor);
  std::vector<double> private274(threads274>1?size_t(threads274)*voxels274:0,0.);
  for(const auto& g:p.groups){
   if(subset<0?!g.subsetMask:!(g.subsetMask&(uint16_t(1)<<subset)))continue;
   const auto& l=p.endpoints[g.l];const auto& r=p.endpoints[g.r];size_t nl=l.ids.size(),nr=r.ids.size(),n=g.rays.size();
   need234((uint64_t(n)*bins*2+4*nr+16)*8<=PLAN_CAP,"Shared projector temporaries exceed 128 MiB");
   std::vector<double> fw(forward?n*bins:0,0.),bw(transpose?n*bins:0,0.),mix(4*nr,0.);std::array<double,16> core{};
   auto output_row=[&](size_t i,size_t j)->int64_t{
    int row=g.map[i*nr+j];if(row<0||(subset>=0&&t.labels[row]!=subset))return -1;
    int64_t dest=rowmap[row];need234(dest>=-1&&dest<rows,"Invalid selected row destination");return dest;
   };
   double start=now234();
   if(transpose){
    #pragma omp parallel for schedule(static) if(bins>1 && nl*nr*bins>=32768)
    for(int64_t bin=0;bin<bins;bin++){try{
    std::vector<double> mix(4*nr,0.);std::array<double,16> core{};
    for(size_t i=0;i<nl;i++)for(size_t j=0;j<nr;j++){
     int64_t row=output_row(i,j);if(row<0)continue;
     int64_t measured=l.ids[i]>r.ids[j]?bins-1-bin:bin;
     double y=values?values[row*bins+measured]:1.;
     for(int a=0;a<4;a++)mix[a*nr+j]+=l.basis[a*nl+i]*y;
    }
    for(int a=0;a<4;a++)for(int b=0;b<4;b++)for(size_t j=0;j<nr;j++)core[4*a+b]+=mix[a*nr+j]*r.basis[b*nr+j];
    for(size_t z=0;z<n;z++){int k=g.rays[z];double sum=0.;for(int a=0;a<4;a++)for(int b=0;b<4;b++)sum+=p.alpha[4*k+a]*core[4*a+b]*p.beta[4*k+b];bw[z*bins+bin]=sum;}
   }catch(...){
    #pragma omp critical(miphys257error)
    {if(!workerError)workerError=std::current_exception();}
   }}
   if(workerError)std::rethrow_exception(workerError);}
   p.last[1]+=now234()-start;start=now234();
   uint64_t segments=0,fallbacks=0,computed=0,used=0;
   #pragma omp parallel for schedule(static) reduction(+:segments,fallbacks,computed,used) if((!transpose && bins>1 && n>=16) || (threads274>1 && n>=64))
   for(size_t z=0;z<n;z++){try{
    if(!forward&&std::all_of(bw.begin()+z*bins,bw.begin()+(z+1)*bins,[](double v){return v==0.;}))continue;
    auto apply=[&](int64_t col,double w,double delay,const double* cached){
     double adjoint=0.;
     for(int64_t bin=0;bin<bins;bin++){
      double q=cached?cached[bin]:bins==1?1.:probability257(delay,edges[bin],edges[bin+1],sigma);
      if(forward)fw[z*bins+bin]+=(w*image[col])*q;
      if(transpose)adjoint+=q*bw[z*bins+bin];
     }
     if(transpose){
      int thread274=0;
#ifdef _OPENMP
      thread274=omp_get_thread_num();
#endif
      double* target274=threads274>1?private274.data()+size_t(thread274)*voxels274:back;
      target274[col]+=w*adjoint;
     }
    };
    int k=g.rays[z];
    if(p.tofPtr){for(uint64_t j=p.tofPtr[k];j<p.tofPtr[k+1];j++){const double* row=p.tofData+j*(bins+2);apply(int64_t(row[0]),row[1]*p.d.trans[k],0,row+2);used++;}}
    else visit257(p,k,[&](int64_t col,double w,double delay){apply(col,w,delay,nullptr);if(bins>1)computed+=bins;},segments,fallbacks);
   }catch(...){
    #pragma omp critical(miphys257error)
    {if(!workerError)workerError=std::current_exception();}
   }}
   if(workerError)std::rethrow_exception(workerError);
   p.segments+=segments;p.fallbacks+=fallbacks;p.tofComputed+=computed;p.tofUsed+=used;
   p.last[0]+=now234()-start;start=now234();
   if(forward){
    #pragma omp parallel for schedule(static) if(bins>1 && g.disjointEndpoints && nl*nr*bins>=32768)
    for(int64_t bin=0;bin<bins;bin++){try{
    std::array<double,16> core{};std::vector<double> mix(4*nr,0.);
    for(size_t z=0;z<n;z++){int k=g.rays[z];for(int a=0;a<4;a++)for(int b=0;b<4;b++)core[4*a+b]+=p.alpha[4*k+a]*(p.beta[4*k+b]*fw[z*bins+bin]);}
    for(int a=0;a<4;a++)for(size_t j=0;j<nr;j++)for(int b=0;b<4;b++)mix[a*nr+j]+=core[4*a+b]*r.basis[b*nr+j];
    for(size_t i=0;i<nl;i++)for(size_t j=0;j<nr;j++){
     int64_t row=output_row(i,j);if(row<0)continue;double sum=0.;for(int a=0;a<4;a++)sum+=l.basis[a*nl+i]*mix[a*nr+j];
     int64_t measured=l.ids[i]>r.ids[j]?bins-1-bin:bin;projection[row*bins+measured]+=sum;
    }
   }catch(...){
    #pragma omp critical(miphys257error)
    {if(!workerError)workerError=std::current_exception();}
   }}
   if(workerError)std::rethrow_exception(workerError);}
   p.last[1]+=now234()-start;
  }
  if(threads274>1){
   #pragma omp parallel for schedule(static)
   for(int64_t col=0;col<voxels274;col++)for(int thread=0;thread<threads274;thread++)back[col]+=private274[size_t(thread)*voxels274+col];
  }
  p.last[2]=now234()-begin;return 0;
 }catch(const std::exception& e){error234=e.what();return 1;}
}
