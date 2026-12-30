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

// Exact integer routing acceleration. No coefficients/probabilities are retained.
// Each lower detector gets a bounded dense interval of higher detector IDs.
// Windows that do not fit use the original unordered_map, including validation.
#include <chrono>
#include <numeric>
struct RoutingStats {
 double buildSeconds=0.;
 uint64_t bytes=0, densePairs=0, fallbackPairs=0, denseLookups=0, fallbackLookups=0;
};
static RoutingStats routing_stats;
static uint64_t routing_budget=256ULL*1024*1024;
extern "C" void routing_configure(uint64_t bytes){routing_budget=bytes;}
extern "C" void routing_begin_pass(){routing_stats=RoutingStats();}
extern "C" void routing_read_stats(double* seconds,uint64_t* counts){
 *seconds=routing_stats.buildSeconds;
 counts[0]=routing_stats.bytes;counts[1]=routing_stats.densePairs;
 counts[2]=routing_stats.fallbackPairs;counts[3]=routing_stats.denseLookups;
 counts[4]=routing_stats.fallbackLookups;
}
struct Index {
 std::unordered_map<uint64_t,int64_t> row;
 struct Window {uint64_t offset=0; uint32_t first=UINT32_MAX,last=0; bool dense=false;};
 std::vector<Window> windows;
 std::vector<int64_t> cells;
 uint64_t detectors=0; bool topology_checked=false;
 void prepare(uint64_t n){
  if(detectors){if(detectors!=n)throw std::runtime_error("Routing detector count changed");return;}
  if(!n||n>UINT32_MAX)throw std::runtime_error("Invalid routing detector count");
  auto start=std::chrono::steady_clock::now();
  detectors=n;
  // Metadata and temporary sorting index are charged against the dense budget.
  uint64_t overhead=n*(sizeof(Window)+sizeof(uint32_t));
  if(overhead>routing_budget){routing_stats.fallbackPairs=row.size();return;}
  windows.resize(n);
  for(const auto& pair:row){
   uint64_t lo=pair.first/n,hi=pair.first%n;
   if(lo>=n||hi<=lo||pair.second < -1)throw std::runtime_error("Invalid routing pair index");
   auto& w=windows[lo];w.first=std::min(w.first,uint32_t(hi));w.last=std::max(w.last,uint32_t(hi));
  }
  std::vector<uint32_t> order(n);std::iota(order.begin(),order.end(),0);
  auto width=[&](uint32_t i)->uint64_t {auto& w=windows[i];return w.first==UINT32_MAX?0:uint64_t(w.last)-w.first+1;};
  std::sort(order.begin(),order.end(),[&](uint32_t a,uint32_t b){return width(a)==width(b)?a<b:width(a)<width(b);});
  uint64_t available=(routing_budget-overhead)/sizeof(int64_t),count=0;
  for(auto i:order){auto size=width(i);if(size&&size<=available-count){auto& w=windows[i];w.dense=true;w.offset=count;count+=size;}}
  cells.assign(count,-2); // -2 absent (error); -1 present but outside this OSEM subset.
  for(const auto& pair:row){
   auto& w=windows[pair.first/n];
   if(w.dense){cells[w.offset+pair.first%n-w.first]=pair.second;routing_stats.densePairs++;}
   else routing_stats.fallbackPairs++;
  }
  routing_stats.bytes=windows.capacity()*sizeof(Window)+cells.capacity()*sizeof(int64_t)+order.capacity()*sizeof(uint32_t);
  if(routing_stats.bytes>routing_budget)throw std::runtime_error("Routing budget exceeded");
  routing_stats.buildSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
 }
 int64_t lookup(uint32_t a,uint32_t b)const{
  uint32_t lo=std::min(a,b),hi=std::max(a,b);
  if(!windows.empty()&&windows[lo].first==UINT32_MAX){routing_stats.denseLookups++;return -2;}
  if(!windows.empty()&&windows[lo].dense){
   routing_stats.denseLookups++;
   const auto& w=windows[lo];
   if(hi<w.first||hi>w.last)return -2;
   return cells[w.offset+hi-w.first];
  }
  routing_stats.fallbackLookups++;
  auto found=row.find(uint64_t(lo)*detectors+hi);
  return found==row.end()?-2:found->second;
 }
};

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
// Diagnostic only. Included after v149's Segment declaration in a PRIVATE copy.
#include <chrono>

struct ProbeTimer {
 double& sum;
 std::chrono::steady_clock::time_point start;
 bool running=true;
 explicit ProbeTimer(double& target):sum(target),start(std::chrono::steady_clock::now()){}
 void stop(){if(running){sum+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();running=false;}}
 ~ProbeTimer(){stop();}
};
struct ProbeSlot {std::vector<Segment> segments;bool valid=false;};
struct ProbeStats {
 double outcomes=0,traversal=0,apply=0;
 uint64_t hits=0,misses=0,segments=0,bytes=0,slots=0;
};
static thread_local std::vector<ProbeSlot> probe_slots;
static thread_local ProbeStats probe_stats;
static thread_local uint64_t probe_budget=0,probe_bytes=0,probe_cursor=0;
static thread_local bool probe_enabled=false;

extern "C" int probe_configure(uint64_t budget,uint64_t slots){
 try {
  std::vector<ProbeSlot>().swap(probe_slots);
  probe_budget=budget;probe_bytes=0;probe_cursor=0;probe_enabled=budget>0;
  // Metadata and a conservative allocator allowance are included in the budget.
  uint64_t count=std::min(slots,budget>64?(budget-64)/sizeof(ProbeSlot):uint64_t(0));
  probe_slots.resize(count);
  probe_bytes=probe_slots.capacity()*sizeof(ProbeSlot)+(count?64:0);
  if(probe_bytes>budget){std::vector<ProbeSlot>().swap(probe_slots);probe_bytes=0;}
  return 0;
 }catch(...){return 1;}
}
extern "C" void probe_begin_pass(){probe_cursor=0;probe_stats=ProbeStats();}
extern "C" void probe_read_stats(double* seconds,uint64_t* counts){
 seconds[0]=probe_stats.outcomes;seconds[1]=probe_stats.traversal;seconds[2]=probe_stats.apply;
 counts[0]=probe_stats.hits;counts[1]=probe_stats.misses;counts[2]=probe_stats.segments;
 counts[3]=probe_bytes;counts[4]=probe_slots.size();
}
static void probe_store(uint64_t key,const std::vector<Segment>& segments){
 if(!probe_enabled||key>=probe_slots.size()||probe_slots[key].valid)return;
 uint64_t bytes=segments.size()*sizeof(Segment)+(segments.empty()?0:64);
 if(bytes>probe_budget-probe_bytes)return;
 auto& slot=probe_slots[key];
 slot.segments=segments;
 bytes=slot.segments.capacity()*sizeof(Segment)+(segments.empty()?0:64);
 if(bytes>probe_budget-probe_bytes){std::vector<Segment>().swap(slot.segments);return;}
 probe_bytes+=bytes;slot.valid=true;
}

static void message(char* out,int n,const std::exception& e){std::snprintf(out,n,"%s",e.what());}
extern "C" size_t projector_frame_size(){return sizeof(Frame);}
static void topology_bind_index(const uint64_t*,const int64_t*,uint64_t);
extern "C" void* projector_index(const uint64_t* keys,const int64_t* rows,uint64_t count,char* error,int n){
 try {auto idx=new Index();try{idx->row.reserve(count);for(uint64_t i=0;i<count;i++){if(i&&keys[i]<=keys[i-1])throw std::runtime_error("Unsorted directional pair index");idx->row.emplace(keys[i],rows?rows[i]:int64_t(i));}topology_bind_index(keys,rows,count);}catch(...){delete idx;throw;}return idx;}
 catch(const std::exception& e){message(error,n,e);return nullptr;}
}
extern "C" void projector_index_free(void* ptr){delete static_cast<Index*>(ptr);}
static double channel(const Frame& f,uint32_t id){if(id>=uint64_t(f.detectors))throw std::runtime_error("Directional detector index out of bounds");return f.channels?f.channels[id]:1.;}
static void outcomes_v182(const Frame& f,const Index& idx,int64_t k,std::vector<Outcome>& out,bool first=false){
 out.clear();
 for(uint64_t l=f.lptr[k];l<f.lptr[k+1];l++){
  uint32_t li=f.lid[l];double lp=f.lp[l]*channel(f,li);if(lp<=0)continue;
  for(uint64_t r=f.rptr[k];r<f.rptr[k+1];r++){
   uint32_t ri=f.rid[r];double rp=f.rp[r]*channel(f,ri);if(rp<=0||f.blocks[li]==f.blocks[ri])continue;
   int64_t found=idx.lookup(li,ri);
   if(found==-2)throw std::runtime_error("Regenerated measured pair missing from compact index");
   double p=lp*rp;if(!std::isfinite(p)||p<0)throw std::runtime_error("Invalid directional response probability");
   if(found>=0){out.push_back({found,p,li>ri});if(first)return;}
  }
 }
}
// Included after the exact v182 fallback outcomes function in a private v149 copy.
// Retain exact integer topology as sparse links or a bitmap; recompute all probabilities.
// The bitmap records selected/missing pairs only. Lossless uint32 row arrays
// accompany masks when representable and within budget; otherwise use the exact index.
// Hoist invariant dense-window checks while constructing exact topology plans.
// No retained mappings, changed row order, probabilities, or missing-pair rules.
struct PairWindowStats {
 uint64_t fastWindows=0,genericWindows=0,fastPairs=0,genericPairs=0;
 uint64_t blockFreeWindows=0,sameBlockSkipped=0;
};
static PairWindowStats pair_window_stats;
extern "C" void pair_window_begin_pass(){pair_window_stats=PairWindowStats();}
extern "C" void pair_window_read_stats(uint64_t* counts){
 uint64_t values[]={pair_window_stats.fastWindows,pair_window_stats.genericWindows,
  pair_window_stats.fastPairs,pair_window_stats.genericPairs,
  pair_window_stats.blockFreeWindows,pair_window_stats.sameBlockSkipped};
 std::copy(values,values+6,counts);
}
struct RightBounds {
 uint32_t first=UINT32_MAX,last=0;
 int64_t blockFirst=INT64_MAX,blockLast=INT64_MIN;
 RightBounds(const Frame& f,const uint32_t* ids,uint32_t count){
  for(uint32_t r=0;r<count;r++){
   first=std::min(first,ids[r]);last=std::max(last,ids[r]);
   blockFirst=std::min(blockFirst,f.blocks[ids[r]]);
   blockLast=std::max(blockLast,f.blocks[ids[r]]);
  }
 }
};
template<bool CheckBlocks,class Consume>
static uint64_t dense_window_rows(const Frame& f,const uint32_t* right,uint32_t count,
 int64_t leftBlock,const int64_t* cells,uint32_t first,Consume&& consume){
 uint64_t queries=0,skipped=0;
 for(uint32_t r=0;r<count;r++){
  if constexpr(CheckBlocks){if(f.blocks[right[r]]==leftBlock){skipped++;continue;}}
  ++queries;
  if(!consume(r,cells[uint64_t(right[r])-first]))break;
 }
 routing_stats.denseLookups+=queries;
 pair_window_stats.fastPairs+=queries;pair_window_stats.sameBlockSkipped+=skipped;
 return queries;
}
template<class Consume>
static uint64_t visit_pair_window(const Frame& f,const Index& idx,uint32_t left,
 const uint32_t* right,uint32_t count,const RightBounds& bounds,Consume&& consume){
 if(count&&left<bounds.first&&!idx.windows.empty()){
  const auto& w=idx.windows[left];
  if(w.dense&&bounds.first>=w.first&&bounds.last<=w.last){
   ++pair_window_stats.fastWindows;
   const int64_t* cells=idx.cells.data()+w.offset;
   const int64_t block=f.blocks[left];
   if(block<bounds.blockFirst||block>bounds.blockLast){
    ++pair_window_stats.blockFreeWindows;
    return dense_window_rows<false>(f,right,count,block,cells,w.first,consume);
   }
   return dense_window_rows<true>(f,right,count,block,cells,w.first,consume);
  }
 }
 ++pair_window_stats.genericWindows;
 uint64_t queries=0,skipped=0;
 for(uint32_t r=0;r<count;r++){
  if(f.blocks[left]==f.blocks[right[r]]){skipped++;continue;}
  ++queries;
  if(!consume(r,idx.lookup(left,right[r])))break;
 }
 pair_window_stats.genericPairs+=queries;pair_window_stats.sameBlockSkipped+=skipped;
 return queries;
}

struct TopologyStats {
 uint64_t calls=0,hits=0,misses=0,buildPairs=0,emitted=0,fallback=0,unsafe=0,rejected=0,resets=0;
 double buildSeconds=0.;
};
static TopologyStats topology_stats;
struct EncodingStats {uint64_t bitmapHits=0,sparseHits=0,bitmapLookups=0;};
static EncodingStats encoding_stats;
struct DirectStats {uint64_t attempts=0,hits=0,fallbacks=0,outcomes=0;double seconds=0.;};
static DirectStats direct_stats;
struct TopologyLink {uint32_t left,right;int64_t row;};
struct TopologyNode {
 uint64_t hash;uint32_t leftCount;
 std::vector<uint32_t> ids;
 std::vector<TopologyLink> links;
 std::vector<uint64_t> mask;
 std::vector<uint32_t> row32;
 TopologyNode* next=nullptr;
};
struct TopologyStore {
 uint64_t budget=0,entryLimit=1024*1024,bytes=0,nodes=0,identityBytes=0;
 bool bound=false,ready=false,saturated=false;
 std::vector<uint64_t> keys;
 std::vector<int64_t> rows,blocks;
 std::vector<TopologyNode*> buckets;
 ~TopologyStore(){clear();}
 void clear(){
  for(auto head:buckets)while(head){auto next=head->next;delete head;head=next;}
  std::vector<TopologyNode*>().swap(buckets);std::vector<uint64_t>().swap(keys);
  std::vector<int64_t>().swap(rows);std::vector<int64_t>().swap(blocks);
  bytes=nodes=identityBytes=0;bound=ready=saturated=false;
 }
 void bind(const uint64_t* k,const int64_t* r,uint64_t count){
  bool same=bound&&keys.size()==count;
  if(same)for(uint64_t i=0;i<count;i++)if(keys[i]!=k[i]||rows[i]!=(r?r[i]:int64_t(i))){same=false;break;}
  if(same)return;
  if(bound)topology_stats.resets++;
  clear();
  if(budget<512||count>(budget-512)/16)return;
  try{
   keys.assign(k,k+count);rows.resize(count);
   for(uint64_t i=0;i<count;i++)rows[i]=r?r[i]:int64_t(i);
   bytes=keys.capacity()*8+rows.capacity()*8+256;
   if(bytes>budget){clear();return;}
   identityBytes=bytes;bound=true;
  }catch(const std::bad_alloc&){clear();}
 }
 void prepare_blocks(const Frame& f){
  if(!bound)return;
  if(ready){
   if(blocks.size()!=uint64_t(f.detectors)||!std::equal(blocks.begin(),blocks.end(),f.blocks))
    throw std::runtime_error("Frozen topology detector blocks changed");
   return;
  }
  if(f.detectors<1||uint64_t(f.detectors)>(budget-bytes)/8){clear();return;}
  try{
   blocks.assign(f.blocks,f.blocks+f.detectors);
   bytes+=blocks.capacity()*8+64;
   uint64_t count=1;
   while(count<65536&&count*2*sizeof(TopologyNode*)<budget/32)count*=2;
   if(bytes>budget||count*sizeof(TopologyNode*)+64>budget-bytes){clear();return;}
   buckets.assign(count,nullptr);bytes+=buckets.capacity()*sizeof(TopologyNode*)+64;
   if(bytes>budget){clear();return;}
   identityBytes=bytes;ready=true;
  }catch(const std::bad_alloc&){clear();}
 }
 const TopologyNode* find(uint64_t hash,uint32_t left,const std::vector<uint32_t>& ids)const{
  for(auto node=buckets[hash&(buckets.size()-1)];node;node=node->next)
   if(node->hash==hash&&node->leftCount==left&&node->ids==ids)return node;
  return nullptr;
 }
 const TopologyNode* insert(uint64_t hash,uint32_t left,const std::vector<uint32_t>& ids,const std::vector<TopologyLink>& links,const std::vector<uint64_t>& mask={},const std::vector<uint32_t>& row32={}){
  uint64_t estimate=sizeof(TopologyNode)+256+ids.size()*4+links.size()*sizeof(TopologyLink)+mask.size()*8+row32.size()*4;
  if(estimate>entryLimit){topology_stats.rejected++;return nullptr;}
  if(estimate>budget-bytes){saturated=true;topology_stats.rejected++;return nullptr;}
  TopologyNode* node=nullptr;
  try{
   node=new TopologyNode();node->hash=hash;node->leftCount=left;node->ids=ids;node->links=links;node->mask=mask;node->row32=row32;
   uint64_t cost=sizeof(TopologyNode)+256+node->ids.capacity()*4+node->links.capacity()*sizeof(TopologyLink)+node->mask.capacity()*8+node->row32.capacity()*4;
   if(cost>budget-bytes||cost>entryLimit){delete node;topology_stats.rejected++;return nullptr;}
   auto slot=hash&(buckets.size()-1);node->next=buckets[slot];buckets[slot]=node;
   bytes+=cost;nodes++;return node;
  }catch(const std::bad_alloc&){delete node;saturated=true;topology_stats.rejected++;return nullptr;}
 }
};
static TopologyStore topology_store;
extern "C" void topology_configure(uint64_t budget,uint64_t entryLimit){
 topology_store.clear();topology_store.budget=budget;topology_store.entryLimit=entryLimit;
}
extern "C" void topology_begin_pass(){pair_window_begin_pass();topology_stats=TopologyStats();encoding_stats=EncodingStats();direct_stats=DirectStats();}
extern "C" void topology_encoding_stats(uint64_t* counts){
 uint64_t masks=0,sparse=0,maskBytes=0,linkBytes=0,rowBytes=0,rowPlans=0;
 for(auto head:topology_store.buckets)for(auto n=head;n;n=n->next){
  if(n->mask.empty())sparse++;else masks++;
  maskBytes+=n->mask.capacity()*8;linkBytes+=n->links.capacity()*sizeof(TopologyLink);
  rowBytes+=n->row32.capacity()*4;if(!n->row32.empty())rowPlans++;
 }
 uint64_t values[]={encoding_stats.bitmapHits,encoding_stats.sparseHits,encoding_stats.bitmapLookups,masks,sparse,maskBytes,linkBytes,rowBytes,rowPlans};
 std::copy(values,values+9,counts);
}
extern "C" void topology_read_stats(double* seconds,uint64_t* counts){
 *seconds=topology_stats.buildSeconds;
 uint64_t values[]={topology_stats.calls,topology_stats.hits,topology_stats.misses,
  topology_stats.buildPairs,topology_stats.emitted,topology_stats.fallback,topology_stats.unsafe,
  topology_stats.rejected,topology_store.bytes,topology_store.nodes,topology_store.identityBytes,topology_stats.resets};
 std::copy(values,values+12,counts);
}
static void topology_bind_index(const uint64_t* keys,const int64_t* rows,uint64_t count){topology_store.bind(keys,rows,count);}
static void topology_prepare_index(Index& idx,const Frame& f){
 if(!idx.topology_checked){topology_store.prepare_blocks(f);idx.topology_checked=true;}
}
static uint64_t topology_hash(uint32_t left,const std::vector<uint32_t>& ids){
 uint64_t h=1469598103934665603ULL;
 h=(h^left)*1099511628211ULL;
 for(auto id:ids)h=(h^id)*1099511628211ULL;
 return h;
}
struct TopologyScratch {
 std::vector<uint32_t> ids;
 std::vector<double> left,right;
 std::vector<TopologyLink> links;
 std::vector<uint64_t> mask;
 std::vector<uint32_t> row32;
};
static thread_local TopologyScratch topology_scratch;
template<class Emit>
static void topology_emit(const Index& idx,const TopologyNode* node,const TopologyScratch& s,bool first,Emit&& emit){
 uint32_t nl=node->leftCount;
 if(!node->mask.empty()){
  encoding_stats.bitmapHits++;
  uint64_t words=(s.right.size()+63)/64,rowCursor=0;
  for(uint32_t l=0;l<nl;l++)for(uint64_t word=0;word<words;word++){
   uint64_t bits=node->mask[uint64_t(l)*words+word];
   while(bits){
    uint32_t r=uint32_t(word*64+__builtin_ctzll(bits));bits&=bits-1;
    int64_t row;
    if(!node->row32.empty()){
     uint32_t packed=node->row32[rowCursor++];row=packed==UINT32_MAX?-2:int64_t(packed);
    }else{row=idx.lookup(s.ids[l],s.ids[nl+r]);encoding_stats.bitmapLookups++;}
    if(row==-2)throw std::runtime_error("Regenerated measured pair missing from compact index");
    if(row<0)throw std::runtime_error("Frozen topology selected row changed");
    double p=s.left[l]*s.right[r];
    if(!std::isfinite(p)||p<0)throw std::runtime_error("Invalid directional response probability");
    emit(row,p,s.ids[l]>s.ids[nl+r]);topology_stats.emitted++;
    if(first)return;
   }
  }
 }else{
  encoding_stats.sparseHits++;
  for(const auto& link:node->links){
   if(link.row==-2)throw std::runtime_error("Regenerated measured pair missing from compact index");
   double p=s.left[link.left]*s.right[link.right];
   if(!std::isfinite(p)||p<0)throw std::runtime_error("Invalid directional response probability");
   emit(link.row,p,s.ids[link.left]>s.ids[nl+link.right]);topology_stats.emitted++;
   if(first)return;
  }
 }
}
static void outcomes(const Frame& f,const Index& idx,int64_t k,std::vector<Outcome>& out,bool first=false){
 ProbeTimer outcomes_timer(probe_stats.outcomes);topology_stats.calls++;
 auto fallback=[&](){topology_stats.fallback++;outcomes_v182(f,idx,k,out,first);};
 if(!topology_store.ready){fallback();return;}
 auto& s=topology_scratch;s.ids.clear();s.left.clear();s.right.clear();out.clear();
 double maxLeft=0.,maxRight=0.;
 // Keep all strictly positive endpoints, in the original order (including duplicates).
 // Unsafe arithmetic takes the original path, preserving its validation behavior.
 for(uint64_t l=f.lptr[k];l<f.lptr[k+1];l++){
  uint32_t id=f.lid[l];
  if(id>=uint64_t(f.detectors)){topology_stats.unsafe++;fallback();return;}
  double p=f.lp[l]*(f.channels?f.channels[id]:1.);
  if(!std::isfinite(p)){topology_stats.unsafe++;fallback();return;}
  if(p>0){s.ids.push_back(id);s.left.push_back(p);maxLeft=std::max(maxLeft,p);}
 }
 if(s.left.empty())return;
 for(uint64_t r=f.rptr[k];r<f.rptr[k+1];r++){
  uint32_t id=f.rid[r];
  if(id>=uint64_t(f.detectors)){topology_stats.unsafe++;fallback();return;}
  double p=f.rp[r]*(f.channels?f.channels[id]:1.);
  if(!std::isfinite(p)){topology_stats.unsafe++;fallback();return;}
  if(p>0){s.ids.push_back(id);s.right.push_back(p);maxRight=std::max(maxRight,p);}
 }
 if(s.right.empty())return;
 if(s.ids.size()>UINT32_MAX||!std::isfinite(maxLeft*maxRight)){
  topology_stats.unsafe++;fallback();return;
 }
 uint32_t nl=s.left.size();uint64_t hash=topology_hash(nl,s.ids);
 auto* node=topology_store.find(hash,nl,s.ids);
 if(node)topology_stats.hits++;
 else {
  topology_stats.misses++;
  if(topology_store.saturated){fallback();return;}
  auto started=std::chrono::steady_clock::now();s.links.clear();
  uint64_t base=sizeof(TopologyNode)+256+s.ids.size()*4;
  uint64_t cap=std::min(topology_store.entryLimit,topology_store.budget-topology_store.bytes);
  if(base>cap){
   if(cap<topology_store.entryLimit)topology_store.saturated=true;
   topology_stats.rejected++;fallback();return;
  }
  uint64_t maxLinks=(cap-base)/sizeof(TopologyLink);
  // Each left endpoint owns ceil(nRight/64) words. No probability or row
  // quantization: bits simply bypass combinations already proved unselected.
  uint64_t words=(s.right.size()+63)/64;
  bool canMask=words>0&&uint64_t(nl)<=(cap-base)/8/words;
  s.mask.clear();s.row32.clear();bool keepRows=canMask;
  if(canMask)s.mask.assign(uint64_t(nl)*words,0);
  bool useMask=false,tooLarge=false,missing=false;
  const auto nr=uint32_t(s.right.size());
  const uint32_t* right=s.ids.data()+nl;
  const RightBounds bounds(f,right,nr);
  for(uint32_t l=0;l<nl&&!tooLarge&&!missing;l++){
   topology_stats.buildPairs+=visit_pair_window(f,idx,s.ids[l],right,nr,bounds,
    [&](uint32_t r,int64_t row)->bool{
   if(row>=0||row==-2){
    if(canMask)s.mask[uint64_t(l)*words+(r>>6)]|=uint64_t(1)<<(r&63);
    if(keepRows){
     if((row!=-2&&uint64_t(row)>=UINT32_MAX)||s.row32.size()>=(cap-base-s.mask.size()*8)/4){
      keepRows=false;s.row32.clear();
     }else s.row32.push_back(row==-2?UINT32_MAX:uint32_t(row));
    }
    if(!useMask){
     if(canMask&&(s.links.size()+1)*sizeof(TopologyLink)>s.mask.size()*8+(keepRows?s.row32.size()*4:0)){
      useMask=true;s.links.clear();
     }else{
      if(s.links.size()>=maxLinks){tooLarge=true;return false;}
      s.links.push_back({l,r,row});
     }
    }
    if(row==-2){missing=true;return false;}
   }
   return true;
   });
  }
  if(!useMask){s.mask.clear();s.row32.clear();}
  if(!tooLarge)node=topology_store.insert(hash,nl,s.ids,s.links,s.mask,s.row32);
  else {if(cap<topology_store.entryLimit)topology_store.saturated=true;topology_stats.rejected++;}
  topology_stats.buildSeconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
  if(!node){fallback();return;}
 }
 topology_emit(idx,node,s,first,[&](int64_t row,double probability,bool reverse){out.push_back({row,probability,reverse});});
}

// Direct accumulation is restricted to an existing safe complete plan. The
// active check normally builds that plan before projector_batch reaches a ray.
// Missing/error/unsafe paths use the original outcome vector before geometry,
// preserving validation order as well as the numerical accumulation order.
static const TopologyNode* topology_direct_prepare(const Frame& f,const Index& idx,int64_t k){
 ProbeTimer timer(probe_stats.outcomes);direct_stats.attempts++;
 auto reject=[]()->const TopologyNode*{direct_stats.fallbacks++;return nullptr;};
 if(!topology_store.ready)return reject();
 auto& s=topology_scratch;s.ids.clear();s.left.clear();s.right.clear();
 double maxLeft=0.,maxRight=0.;
 for(uint64_t l=f.lptr[k];l<f.lptr[k+1];l++){
  uint32_t id=f.lid[l];if(id>=uint64_t(f.detectors))return reject();
  double p=f.lp[l]*(f.channels?f.channels[id]:1.);if(!std::isfinite(p))return reject();
  if(p>0){s.ids.push_back(id);s.left.push_back(p);maxLeft=std::max(maxLeft,p);}
 }
 if(s.left.empty())return reject();
 for(uint64_t r=f.rptr[k];r<f.rptr[k+1];r++){
  uint32_t id=f.rid[r];if(id>=uint64_t(f.detectors))return reject();
  double p=f.rp[r]*(f.channels?f.channels[id]:1.);if(!std::isfinite(p))return reject();
  if(p>0){s.ids.push_back(id);s.right.push_back(p);maxRight=std::max(maxRight,p);}
 }
 if(s.right.empty()||s.ids.size()>UINT32_MAX||!std::isfinite(maxLeft*maxRight))return reject();
 uint32_t nl=s.left.size();
 const auto* node=topology_store.find(topology_hash(nl,s.ids),nl,s.ids);
 if(!node)return reject();
 // The builder terminates at the first missing pair; its sentinel is last.
 if(node->mask.empty()){
  if(node->links.empty()||node->links.back().row<0)return reject();
 }else if(!node->row32.empty()){
  if(node->row32.back()==UINT32_MAX)return reject();
 }else{
  uint64_t word=node->mask.size();while(word&&node->mask[word-1]==0)--word;
  if(!word)return reject();--word;
  uint64_t words=(s.right.size()+63)/64;
  uint32_t l=word/words,r=(word%words)*64+63-__builtin_clzll(node->mask[word]);
  if(idx.lookup(s.ids[l],s.ids[nl+r])<0)return reject();
 }
 topology_stats.calls++;topology_stats.hits++;direct_stats.hits++;
 return node;
}
static uint64_t topology_direct_apply(const Frame& f,const Index& idx,const TopologyNode* node,const std::vector<Segment>& seg){
 ProbeTimer timer(probe_stats.apply);ProbeTimer direct_timer(direct_stats.seconds);
 double value=0.,adjoint=0.;uint64_t count=0;
 if(f.projection)for(const auto& s:seg)value+=s.w*f.image[s.col];
 const double* y=f.projection?f.backvalues:f.values;
 topology_emit(idx,node,topology_scratch,false,[&](int64_t row,double p,bool){
  if(f.projection)f.projection[row]+=p*value;
  if(f.back)adjoint+=p*(y?y[row]:1.);
  count++;
 });
 if(f.back)for(const auto& s:seg)f.back[s.col]+=s.w*adjoint;
 direct_stats.outcomes+=count;return count;
}
extern "C" void topology_direct_stats(double* seconds,uint64_t* counts){
 *seconds=direct_stats.seconds;
 uint64_t values[]={direct_stats.attempts,direct_stats.hits,direct_stats.fallbacks,direct_stats.outcomes};
 std::copy(values,values+4,counts);
}

extern "C" int projector_active(void* ptr,Frame* f,char* error,int n){
 try {auto& idx=*static_cast<Index*>(ptr);idx.prepare(f->detectors);topology_prepare_index(idx,*f);std::vector<Outcome> out;
  for(int64_t k=f->begin;k<f->end;k++){f->active[k]=0;if(f->weight[k]<=0)continue;outcomes(*f,idx,k,out,true);f->active[k]=!out.empty();}return 0;
 }catch(const std::exception& e){message(error,n,e);return 1;}
}
static double cdf(double x){return .5*std::erfc(-x/std::sqrt(2.));}
static double probability(double mean,double lo,double hi,double sigma){
 double a=(lo-mean)/sigma,b=(hi-mean)/sigma;
 return std::max(0.,a>=0?cdf(-a)-cdf(-b):cdf(b)-cdf(a));
}
static void apply(const Frame& f,const std::vector<Outcome>& out,const std::vector<Segment>& seg){
 ProbeTimer apply_timer(probe_stats.apply);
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
  auto& idx=*static_cast<Index*>(ptr);idx.prepare(f->detectors);topology_prepare_index(idx,*f);std::vector<Outcome> out;std::vector<double> cuts;std::vector<Segment> seg;
  cuts.reserve(f->nx+f->ny+f->nz+2);seg.reserve(f->nx+f->ny+f->nz+1);
  const int64_t dims[3]={f->nx,f->ny,f->nz},plane=f->nx*f->ny;
  double spacing[3];for(int j=0;j<3;j++)spacing[j]=(f->high[j]-f->low[j])/dims[j];
  const uint64_t probe_base=probe_cursor;probe_cursor+=f->rays;
  for(int64_t k=f->begin;k<f->end;k++){
   if(!f->active[k]||f->weight[k]<=0)continue;
   const auto* direct=f->bins==1?topology_direct_prepare(*f,idx,k):nullptr;
   if(!direct){outcomes(*f,idx,k,out);if(out.empty())continue;}
   ProbeTimer traversal_timer(probe_stats.traversal);
   const uint64_t probe_key=probe_base+k;
   bool hit=probe_enabled&&probe_key<probe_slots.size()&&probe_slots[probe_key].valid;
   if(hit){seg=probe_slots[probe_key].segments;probe_stats.hits++;}
   else {probe_stats.misses++;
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
   probe_stats.segments+=seg.size();probe_store(probe_key,seg);
   }
   traversal_timer.stop();
   if(seg.empty())continue;
   uint64_t outcomes_count;
   if(direct)outcomes_count=topology_direct_apply(*f,idx,direct,seg);
   else{apply(*f,out,seg);outcomes_count=out.size();}
   f->counts[0]++;f->counts[1]+=seg.size();f->counts[2]+=outcomes_count;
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
