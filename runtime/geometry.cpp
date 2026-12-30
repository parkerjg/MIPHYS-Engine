// Python owns the uncompressed CSR slabs and pins their arrays for this store's lifetime.
#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>
#include <omp.h>

struct Span {
    uint32_t base, begin, end;
    const uint64_t *offset;
    const uint32_t *voxel;
    const double *weight;
    const uint8_t *mask;
};
struct Store {
    std::vector<Span> spans;
    uint64_t bytes = 0;
};
extern "C" void* geo_new() { return new(std::nothrow) Store; }
extern "C" void geo_free(Store *s) { delete s; }
extern "C" uint64_t geo_bytes(const Store *s) { return s->bytes + s->spans.capacity()*sizeof(Span); }

extern "C" int geo_add(Store *s, uint32_t base, int rows, int, const uint64_t *ptr,
                       const uint32_t *voxel, const double *weight, const uint8_t *mask) {
    if (!s || rows < 0) return 1;
    try {
        for (uint32_t i=0; i<uint32_t(rows); i+=128) {
            s->spans.push_back({base,i,std::min(i+128,uint32_t(rows)),ptr,voxel,weight,mask});
        }
        s->bytes += 12*ptr[rows]+8*(uint64_t(rows)+1);
        return 0;
    } catch (const std::bad_alloc&) { return 1; }
}
extern "C" int geo_apply(const Store *s, int sub, int back, int threads, uint64_t nv,
                         const double *att, const double *x, double *out, double *priv) {
    // Acquisition projects each owned LOR once for the entire detector readout.
    const bool all_subsets = sub == 8 && back == 0;
    if (!s || sub < 0 || (sub > 7 && !all_subsets)) return 1;
    const unsigned active = all_subsets ? 0xffu : (1u << sub);
    #pragma omp parallel num_threads(threads)
    {
        auto *local = priv + uint64_t(omp_get_thread_num())*nv;
        if (back==1) std::fill(local,local+nv,0.);
        #pragma omp for schedule(static)
        for (size_t k=0; k<s->spans.size(); ++k) {
            const auto& b=s->spans[k];
            for (auto i=b.begin; i<b.end; ++i) {
                if (!(b.mask[i] & active)) continue;
                auto row=b.base+i;
                auto begin=b.offset[i], end=b.offset[i+1];
                if (back) {
                    double factor=x[row]*att[row];
                    for (auto j=begin; j<end; ++j) local[b.voxel[j]]+=factor*b.weight[j];
                } else {
                    double sum=0.;
                    for (auto j=begin; j<end; ++j) sum+=b.weight[j]*x[b.voxel[j]];
                    out[row]=sum*att[row];
                }
            }
        }
        if (back==1) {
            #pragma omp for schedule(static)
            for (uint64_t i=0; i<nv; ++i) {
                double sum=0.;
                for (int t=0;t<omp_get_num_threads();++t) sum+=priv[uint64_t(t)*nv+i];
                out[i]=sum;
            }
        }
    }
    return 0;
}

// One clear/reduction per subset across every loaded geometry group. The
// single-thread case uses the rank correction directly and needs neither copy.
extern "C" void geo_reduce(int threads, uint64_t nv, const double *priv, double *out) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (uint64_t v=0;v<nv;++v) {
        double sum=0.;
        for(int t=0;t<threads;++t) sum+=priv[uint64_t(t)*nv+v];
        out[v]=sum;
    }
}

// Called after a base coefficient block is computed or read from the scanner cache.
extern "C" void scale_channels(int rows, int threads, const uint32_t* pairs,
                               const int32_t* neighbors, const double* factors,
                               double* left, double* right) {
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads > 1)
    for (int row=0; row<rows; ++row) {
        for (int k=0; k<81; ++k) {
            const int a=neighbors[size_t(pairs[2*row])*81+k];
            const int b=neighbors[size_t(pairs[2*row+1])*81+k];
            const size_t index=size_t(row)*81+k;
            left[index] *= a<0 ? 0.0 : factors[a];
            right[index] *= b<0 ? 0.0 : factors[b];
        }
    }
}

// With #12 off, each owned LOR addresses exactly one ideal detector bin.
extern "C" void direct_support(int rows, int faces, int pos, const uint32_t* pairs,
                               const double* factors, uint8_t* mask, double* mass, int* rect) {
    for (int i=0; i<rows; ++i) {
        const int a=pairs[2LL*i], b=pairs[2LL*i+1], fa=a/pos, fb=b/pos;
        const int sub=((fa+fb)/2)%8;
        mask[i]=uint8_t(1u<<sub);
        mass[int64_t(sub)*rows+i]=factors[i];
        int* r=rect+4*(fa*faces+fb);
        if (r[0]<0) { r[0]=a; r[1]=a+1; r[2]=b; r[3]=b+1; }
        else { r[0]=std::min(r[0],a); r[1]=std::max(r[1],a+1);
               r[2]=std::min(r[2],b); r[3]=std::max(r[3],b+1); }
    }
}

extern "C" void direct_response(int rows,int faces,int pos,int sub,int back,int threads,
                                const uint32_t* pairs,const double* factors,const uint8_t* mask,
                                double* const* tiles,const int* rect,double* lines) {
    // The sorted pair list is unique. Every iteration updates a distinct cell.
    #pragma omp parallel for num_threads(threads) if(threads>1)
    for (int i=0; i<rows; ++i) {
        if (!(mask[i]&(1u<<sub))) continue;
        const int a=pairs[2LL*i],b=pairs[2LL*i+1],tile=(a/pos)*faces+b/pos;
        const int* r=rect+4*tile;
        auto& v=tiles[tile][int64_t(a-r[0])*(r[3]-r[2])+b-r[2]];
        if (back) lines[i]=factors[i]*v;
        else v+=factors[i]*lines[i];
    }
}
