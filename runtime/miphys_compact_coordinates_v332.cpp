// Integer-only coordinate support. No probabilities, ray tracing or pruning.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
struct Support332 { uint64_t n, words, budget; std::vector<uint64_t> bits; std::vector<uint8_t> active; };
static thread_local const char* error332="";
extern "C" const char* coordinates_error332(){return error332;}
extern "C" void* coordinates_build332(uint64_t n,uint64_t positions,const uint32_t* pairs,uint64_t count,const uint64_t* ptr,const uint32_t* dest,uint64_t nd,uint64_t budget){
 try {
  if(!n||!positions||n%positions||n>UINT32_MAX||n>UINT64_MAX/n)throw std::runtime_error("Invalid detector dimensions");
  uint64_t words=(n+63)/64;
  if(n>budget/(words*8+1)||n*(words*8+1)+words*8+n*8>budget)throw std::runtime_error("Coordinate bitset exceeds worker memory budget");
  if(ptr[0]||ptr[n]!=nd)throw std::runtime_error("Invalid endpoint support index");
  for(uint64_t a=0;a<n;a++)if(ptr[a]>ptr[a+1])throw std::runtime_error("Unordered endpoint support index");
  for(uint64_t i=0;i<nd;i++)if(dest[i]>=n)throw std::runtime_error("Invalid endpoint support destination");
  auto s=std::make_unique<Support332>();s->n=n;s->words=words;s->budget=budget;s->bits.resize(n*words);s->active.resize(n);
  std::vector<uint64_t> mask(words),right;right.reserve(n);
  for(uint64_t i=0;i<count;i++){
   uint64_t a=pairs[2*i],b=pairs[2*i+1];if(a>=b||b>=n||(i&&a<pairs[2*(i-1)]))throw std::runtime_error("Invalid or ungrouped incident pairs");
   s->bits[a*words+b/64]|=uint64_t(1)<<(b%64);s->active[a]=1;
  }
  for(uint64_t first=0;first<count;){
   uint64_t a0=pairs[2*first],last=first+1;while(last<count&&pairs[2*last]==a0)last++;
   std::fill(mask.begin(),mask.end(),0);right.clear();
   for(uint64_t i=first;i<last;i++)for(uint64_t j=ptr[pairs[2*i+1]];j<ptr[pairs[2*i+1]+1];j++){
    uint64_t b=dest[j],bit=uint64_t(1)<<(b%64);if(!(mask[b/64]&bit)){mask[b/64]|=bit;right.push_back(b);}
   }
   for(uint64_t j=ptr[a0];j<ptr[a0+1];j++){
    uint64_t a=dest[j],start=(a/positions+1)*positions;
    if(start<n){uint64_t w=start/64;s->bits[a*words+w]|=mask[w]&(~uint64_t(0)<<(start%64));for(w++;w<words;w++)s->bits[a*words+w]|=mask[w];s->active[a]=1;}
    for(auto b:right)if(b/positions<a/positions){s->bits[b*words+a/64]|=uint64_t(1)<<(a%64);s->active[b]=1;}
   }
   first=last;
  }
  return s.release();
 }catch(const std::bad_alloc&){error332="Coordinate allocation failed";return nullptr;}catch(const std::exception& e){
  // All validation errors above use static literals; copy into a bounded buffer.
  static thread_local char msg[256];auto p=e.what();size_t i=0;for(;p[i]&&i<255;i++)msg[i]=p[i];msg[i]=0;error332=msg;return nullptr;
 }
}
static uint64_t runs332(Support332* s,uint64_t* starts,uint64_t* lengths,uint64_t* pairs){
 uint64_t count=0,total=0,end=0;
 for(uint64_t a=0;a<s->n;a++)if(s->active[a])for(uint64_t w=0;w<s->words;w++){
  uint64_t bits=s->bits[a*s->words+w];
  while(bits){unsigned b=__builtin_ctzll(bits);uint64_t shifted=bits>>b;unsigned len=(~shifted)?__builtin_ctzll(~shifted):64;
   uint64_t start=a*s->n+w*64+b;total+=len;
   if(count&&start==end){if(lengths)lengths[count-1]+=len;}else{if(starts){starts[count]=start;lengths[count]=len;}count++;}
   end=start+len;if(len==64)bits=0;else bits&=~(((uint64_t(1)<<len)-1)<<b);
  }
 }
 if(pairs)*pairs=total;return count;
}
extern "C" uint64_t coordinates_count332(void* h,uint64_t* pairs){return runs332(static_cast<Support332*>(h),nullptr,nullptr,pairs);}
extern "C" void coordinates_fill332(void* h,uint64_t* starts,uint64_t* lengths){runs332(static_cast<Support332*>(h),starts,lengths,nullptr);}
extern "C" void coordinates_free332(void* h){delete static_cast<Support332*>(h);}
