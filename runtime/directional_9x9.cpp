// Detector response ONLY. Each thread owns an ordinal interval of unique LORs.
// Cached FP64 9x9 endpoint means; no combined pair coefficients or angle lookup in apply().
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <omp.h>
extern "C" int directional_lookup(int,int,int,int,int,int,int,int,const double*,const double*,const double*,const double*,const uint64_t*,const int32_t*,const double*,const uint32_t*,const double*,const double*,uint64_t*,uint32_t*,double*,char*,int);
static inline uint64_t cut(uint64_t n,int t,int T){return n*uint64_t(t)/uint64_t(T);}
static inline int mod(int i,int n){return (i%n+n)%n;}
static inline int tang(uint32_t d,int nz){return d/nz;}
// For each original LOR endpoint, average the 16 ORIGINAL correlated directions
// at that endpoint. Product of these two endpoint means is an explicit approximation.
// This wrapper calls the existing, unchanged v146 interpolation for each ray.
extern "C" int prepare9(uint64_t rows,int nf,int nt,int nz,int grid,int np,int na,int maxout,int threads,
 const uint32_t* pairs,const double* nodes,const double* polar,const double* azimuth,const double* normals,const double* size,
 const uint64_t* ptr,const int32_t* delta,const double* prob,double* wa,double* wb,double* stats,int* actual){
 const int ring=nf*nt,nd=ring*nz,pos=nt*nz,B=32;std::atomic<int> fail(0);std::atomic<uint64_t> done(0);double begin=omp_get_wtime();
 #pragma omp parallel num_threads(threads)
 {
 const int tid=omp_get_thread_num(),team=omp_get_num_threads();
 #pragma omp single
 *actual=team;
 const uint64_t lo=cut(rows,tid,team),hi=cut(rows,tid+1,team);
 std::vector<uint32_t> ix(B*32),ids(uint64_t(B)*32*maxout);
 std::vector<double> dir(B*32*3),ent(B*32*2),values(uint64_t(B)*32*maxout);
 std::vector<uint64_t> outptr(B*32+1);
 double s[8]={};char error[1024]={};uint64_t reported=0;
 for(uint64_t start=lo;start<hi && !fail.load();start+=B){
   const int count=int(std::min(uint64_t(B),hi-start));
   for(int r=0;r<count;r++){
    const auto a=pairs[2*(start+r)],b=pairs[2*(start+r)+1];
    if(a>=b||b>=uint32_t(nd)){fail=1;break;}
    for(int qa=0;qa<4;qa++)for(int qb=0;qb<4;qb++){
     int q=4*qa+qb,k=32*r+q;double d[3],ss=0;
     for(int j=0;j<3;j++){d[j]=nodes[(uint64_t(b)*4+qb)*3+j]-nodes[(uint64_t(a)*4+qa)*3+j];ss+=d[j]*d[j];}
     double norm=std::sqrt(ss);if(!(norm>0)){fail=1;break;}
     ix[k]=a;ix[k+16]=b;
     for(int j=0;j<3;j++){dir[3*k+j]=-d[j]/norm;dir[3*(k+16)+j]=d[j]/norm;}
     ent[2*k]=(qa<2?-1.:1.)*size[0]/(2*std::sqrt(3.));ent[2*k+1]=(qa%2?1.:-1.)*size[1]/(2*std::sqrt(3.));
     ent[2*(k+16)]=(qb<2?-1.:1.)*size[0]/(2*std::sqrt(3.));ent[2*(k+16)+1]=(qb%2?1.:-1.)*size[1]/(2*std::sqrt(3.));
    }
   }
   if(fail.load())break;
   int rc=directional_lookup(count*32,nf,nt,nz,grid,np,na,maxout,polar,azimuth,normals,size,ptr,delta,prob,ix.data(),dir.data(),ent.data(),outptr.data(),ids.data(),values.data(),error,sizeof(error));
   if(rc){std::fprintf(stderr,"directional_lookup failed at row %llu: %s\n",(unsigned long long)start,error);fail=2;break;}
   for(int r=0;r<count;r++){
    double* A=wa+81*(start+r);double* Bp=wb+81*(start+r);std::fill(A,A+81,0.);std::fill(Bp,Bp+81,0.);
    double total[2]={},retained[2]={},origpair=0,trimmedpair=0; // correlated mass before same-face selection
    double samplemass[2][16]={},sampletrim[2][16]={};
    for(int side=0;side<2;side++){
     uint32_t d=pairs[2*(start+r)+side];double* dst=side?Bp:A;
     for(int q=0;q<16;q++){
      int k=r*32+side*16+q;
      for(uint64_t j=outptr[k];j<outptr[k+1];j++){
       int h=ids[j];double v=values[j];if(h<0||h>=nd||!std::isfinite(v)||v<0){fail=3;break;}
       int dt=mod(tang(h,nz)-tang(d,nz)+ring/2,ring)-ring/2,dz=h%nz-int(d%nz);
       total[side]+=v/16;samplemass[side][q]+=v;
       if(dt>=-4&&dt<=4&&dz>=-4&&dz<=4){dst[(dt+4)*9+dz+4]+=v/16;retained[side]+=v/16;sampletrim[side][q]+=v;}
      }
     }
    }
    for(int q=0;q<16;q++){origpair+=samplemass[0][q]*samplemass[1][q]/16;trimmedpair+=sampletrim[0][q]*sampletrim[1][q]/16;}
    s[0]+=total[0]+total[1];s[1]+=retained[0]+retained[1];s[2]+=origpair;s[3]+=trimmedpair;s[4]+=total[0]*total[1];s[5]+=retained[0]*retained[1];
    for(int i=0;i<81;i++)s[6]+=(A[i]>0)+(Bp[i]>0);
    s[7]+=1;
   }
   reported+=count;
   if(reported>=65536 || start+count==hi){uint64_t before=done.fetch_add(reported),now=before+reported;reported=0;if(now/1000000!=before/1000000||now==rows){std::fprintf(stdout,"PSF preparation: %llu/%llu LORs %.1fs\n",(unsigned long long)now,(unsigned long long)rows,omp_get_wtime()-begin);std::fflush(stdout);}}
 }
 for(int k=0;k<8;k++)stats[tid*8+k]=s[k];
 }
 return fail.load()||*actual!=threads;
}
// Padded axial columns make the 9-element inner loop contiguous even at an edge.
// Only valid, physical detector rows are allocated. Invalid axial PSF weights are zero.
extern "C" int apply9(uint64_t rows,int nf,int nt,int nz,int threads,int transpose,
 const uint32_t* pairs,const double* wa,const double* wb,const double* x,double* z,
 const int32_t* nbr,const int32_t* slots,const uint64_t* buffers,const uint64_t* sizes,
 double* times,double* expected,int* actual){
 const int ring=nf*nt,nd=ring*nz,pos=nt*nz,width=ring*(nz+8);std::atomic<int> fail(0);
 #pragma omp parallel num_threads(threads)
 {
  const int tid=omp_get_thread_num(),team=omp_get_num_threads();
  #pragma omp single
  *actual=team;
  double* buf=reinterpret_cast<double*>(uintptr_t(buffers[tid]));const int32_t* slot=slots+uint64_t(tid)*nd;
  double start=omp_get_wtime();if(!transpose)std::fill(buf,buf+sizes[tid],0.);times[2*tid]=omp_get_wtime()-start;start=omp_get_wtime();
  double mass=0;
  for(uint64_t k=cut(rows,tid,team);k<cut(rows,tid+1,team);k++){
   const int a=pairs[2*k],b=pairs[2*k+1],bt=b/nz,bz=b%nz;const double* A=wa+81*k,*B=wb+81*k;double y=0;
   int bbase[9],bf[9];for(int t=0;t<9;t++){int tt=mod(bt+t-4,ring);bbase[t]=tt*(nz+8)+bz;bf[t]=tt/nt;}
   // Reused across all 81 left destinations. Precomputed B weights are contiguous.
   for(int i=0;i<81;i++){
    const int da=nbr[uint64_t(a)*81+i];double p=A[i];if(p==0)continue;
    if(da<0||slot[da]<0){fail=1;continue;}
    double* row=buf+uint64_t(slot[da])*width;int fa=da/pos;
    if(!transpose){
     double v=x[k]*p;
     for(int t=0;t<9;t++)if(fa!=bf[t]){
      double* dst=row+bbase[t];const double* w=B+9*t;
      #pragma omp simd
      for(int j=0;j<9;j++)dst[j]+=v*w[j];
     }
    }else{
     double d=0.;
     for(int t=0;t<9;t++)if(fa!=bf[t]){
      const double* src=row+bbase[t],*w=B+9*t;double dot=0.;
      #pragma omp simd reduction(+:dot)
      for(int j=0;j<9;j++)dot+=src[j]*w[j];
      d+=dot;
     }
     y+=p*d;
    }
   }
   if(transpose)z[k]=y;
  }
  times[2*tid+1]=omp_get_wtime()-start;expected[tid]=mass;
 }
 return fail.load()||*actual!=threads;
}
extern "C" int reduce9(int n,int nz,int count,int threads,const uint32_t* rows,const int32_t* slots,const uint64_t* buffers,double* out){
 int ring=n/nz,width=ring*(nz+8),actual=0;
 #pragma omp parallel num_threads(threads)
 {
  #pragma omp single
  actual=omp_get_num_threads();
  #pragma omp for schedule(static)
  for(int i=0;i<count;i++){
   double* dst=out+uint64_t(i)*n;std::fill(dst,dst+n,0.);
   for(int t=0;t<threads;t++){
    int idx=slots[uint64_t(t)*n+rows[i]];if(idx<0)continue;
    const double* src=reinterpret_cast<const double*>(uintptr_t(buffers[t]))+uint64_t(idx)*width;
    for(int r=0;r<ring;r++){
     const double* s=src+r*(nz+8)+4;double* d=dst+r*nz;
     #pragma omp simd
     for(int j=0;j<nz;j++)d[j]+=s[j];
    }
   }
  }
 }
 return actual!=threads;
}

// Independent mass accounting outside the timed kernel: sum endpoint masses,
// subtract the mass where both recorded detectors occupy the same face.
extern "C" double accepted9(uint64_t rows,int nf,int nt,int nz,int threads,
 const uint32_t* pairs,const double* wa,const double* wb,const double* x,const int32_t* nbr){
 int pos=nt*nz;double total=0;
 #pragma omp parallel for num_threads(threads) schedule(static) reduction(+:total)
 for(uint64_t k=0;k<rows;k++){
  int a=pairs[2*k],b=pairs[2*k+1];const double* A=wa+81*k,*B=wb+81*k;
  // At most nine tangential face groups. The mass formula is independent of
  // destination accumulation and respects truncation and final same-face mask.
  double sa=0,sb=0,overlap=0,am[9]={},bm[9]={};int af[9],bf[9];
  for(int t=0;t<9;t++){
   af[t]=mod(a/nz+t-4,nf*nt)/nt;bf[t]=mod(b/nz+t-4,nf*nt)/nt;
   for(int j=0;j<9;j++){am[t]+=A[t*9+j];bm[t]+=B[t*9+j];}
   sa+=am[t];sb+=bm[t];
  }
  for(int i=0;i<9;i++)for(int j=0;j<9;j++)if(af[i]==bf[j])overlap+=am[i]*bm[j];
  total+=x[k]*(sa*sb-overlap);
 }
 return total;
}
extern "C" int clear9(int threads,const uint64_t* buffers,const uint64_t* sizes){
 int actual=0;
 #pragma omp parallel num_threads(threads)
 {
  int t=omp_get_thread_num();
  #pragma omp single
  actual=omp_get_num_threads();
  double* b=reinterpret_cast<double*>(uintptr_t(buffers[t]));std::fill(b,b+sizes[t],0.);
 }
 return actual!=threads;
}
extern "C" int fillprobe9(int n,int nz,int threads,int count,const uint32_t* rows,const int32_t* slots,const uint64_t* buffers,const uint64_t* sizes,const double* halo){
 int actual=0,ring=n/nz,width=ring*(nz+8);
 #pragma omp parallel num_threads(threads)
 {
  int t=omp_get_thread_num();
  #pragma omp single
  actual=omp_get_num_threads();
  double* b=reinterpret_cast<double*>(uintptr_t(buffers[t]));std::fill(b,b+sizes[t],0.);
  for(int i=0;i<count;i++){
   int slot=slots[uint64_t(t)*n+rows[i]];if(slot<0)continue;
   double* dest=b+uint64_t(slot)*width;const double* src=halo+uint64_t(i)*n;
   for(int r=0;r<ring;r++)std::copy(src+r*nz,src+(r+1)*nz,dest+r*(nz+8)+4);
  }
 }
 return actual!=threads;
}
