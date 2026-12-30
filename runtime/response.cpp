#include <algorithm>
#include <cstdint>
#include <omp.h>
#include <vector>
#include <limits>
using i64=int64_t;
using u32=uint32_t;
struct Rect {int amin,amax,bmin,bmax;};
static void merge(Rect& target,const Rect& r){
    if(target.amax<0){target=r;return;}
    target.amin=std::min(target.amin,r.amin);target.amax=std::max(target.amax,r.amax);
    target.bmin=std::min(target.bmin,r.bmin);target.bmax=std::max(target.bmax,r.bmax);
}
static int subset(int a,int b){return ((a+b)/2)%8;}

// The two endpoint stencils each span at most nine tangential positions.
// Split their probability mass by destination face to compute R^T M_s 1.
struct Group {int face,low,high;double mass;};
static int groups(int d,const int* nb,const double* w,int pos, Group* g){
    int n=0;
    for(int j=0;j<81;++j){
        int b=nb[i64(d)*81+j]; if(b<0 || w[j]==0)continue;
        int f=b/pos,k=0;while(k<n && g[k].face!=f)++k;
        if(k==n)g[n++]={f,b,b+1,0.};
        g[k].low=std::min(g[k].low,b);g[k].high=std::max(g[k].high,b+1);
        g[k].mass+=w[j];
    }
    return n;
}
extern "C" void support(int rows,int faces,int pos,int threads,const u32* pairs,
    const int* nb,const double* wa,const double* wb,uint8_t* mask,double* sensitivity,Rect* bounds){
    int n=faces*pos;
    #pragma omp parallel num_threads(threads)
    {
        std::vector<Rect> rect(faces*faces,{n,-1,n,-1});
        #pragma omp for schedule(static)
        for(int k=0;k<rows;++k){
            int a=pairs[2*k],b=pairs[2*k+1];
            Group A[9],B[9];int na=groups(a,nb,wa+i64(k)*81,pos,A),nbb=groups(b,nb,wb+i64(k)*81,pos,B);
            for(int i=0;i<na;++i)for(int j=0;j<nbb;++j){
                int fa=A[i].face,fb=B[j].face;if(fa==fb)continue;
                int s=subset(fa,fb);mask[k]|=(1<<s);
                sensitivity[i64(s)*rows+k]+=A[i].mass*B[j].mass;
                merge(rect[fa*faces+fb],{A[i].low,A[i].high,B[j].low,B[j].high});
            }
        }
        #pragma omp critical
        for(int i=0;i<faces*faces;++i)if(rect[i].amax>=0)merge(bounds[i],rect[i]);
    }
}
// A single thread owns every write to an oriented output row.
extern "C" void response_forward(int n,int pos,int nz,int sub,int threads,const u32* pairs,
    const int* start,const int* nb,const uint8_t* mask,const double* wa,const double* wb,
    const double* projection,double*const* tile,const Rect* rect){
    int faces=n/pos;
    #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
    for(int row=0;row<n;++row){
        int fa=row/pos;
        for(int i=0;i<81;++i){
            int a=nb[i64(row)*81+80-i]; if(a<0)continue;
            for(int k=start[a];k<start[a+1];++k){
                if(!(mask[k]&(1<<sub)))continue;
                double v=wa[i64(k)*81+i]*projection[k]; if(v==0)continue;
                int b=pairs[2*k+1];
                int z=b%nz, first=std::max(0,4-z), last=std::min(9,nz+4-z);
                for(int j=0;j<81;j+=9){
                    int mid=nb[i64(b)*81+j+4],fb=mid/pos,t=fa*faces+fb;
                    if(fa==fb || subset(fa,fb)!=sub || !tile[t])continue;
                    auto r=rect[t];int lo=std::max(first,r.bmin-mid+4),hi=std::min(last,r.bmax-mid+4);
                    if(lo>=hi || row<r.amin || row>=r.amax)continue;
                    double* dst=tile[t]+(i64(row-r.amin)*(r.bmax-r.bmin)+mid-r.bmin+lo-4);
                    const double* w=wb+i64(k)*81+j+lo;
                    #pragma omp simd
                    for(int u=0;u<hi-lo;++u)dst[u]+=v*w[u];
                }
            }
        }
    }
}
extern "C" void response_back(int rows,int faces,int pos,int nz,int sub,int threads,const u32* pairs,
    const int* nb,const uint8_t* mask,const double* wa,const double* wb,
    double*const* tile,const Rect* rect,double* out){
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int k=0;k<rows;++k){
        double sum=0;
        if(mask[k]&(1<<sub)){
            int a=pairs[2*k],b=pairs[2*k+1];
            for(int i=0;i<81;++i){
                int row=nb[i64(a)*81+i];double left=wa[i64(k)*81+i];
                if(row<0||left==0)continue;
                int fa=row/pos;double v=0;
                int z=b%nz, first=std::max(0,4-z), last=std::min(9,nz+4-z);
                for(int j=0;j<81;j+=9){
                    int mid=nb[i64(b)*81+j+4],fb=mid/pos,t=fa*faces+fb;
                    if(fa==fb || subset(fa,fb)!=sub || !tile[t])continue;
                    auto r=rect[t];int lo=std::max(first,r.bmin-mid+4),hi=std::min(last,r.bmax-mid+4);
                    if(lo>=hi || row<r.amin || row>=r.amax)continue;
                    const double* src=tile[t]+(i64(row-r.amin)*(r.bmax-r.bmin)+mid-r.bmin+lo-4);
                    const double* w=wb+i64(k)*81+j+lo;
                    double dot=0.;
                    #pragma omp simd reduction(+:dot)
                    for(int u=0;u<hi-lo;++u)dot+=src[u]*w[u];
                    v+=dot;
                }
                sum+=left*v;
            }
        }
        out[k]=sum;
    }
}
