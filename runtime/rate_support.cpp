// R^T D 1 for each subset. Group labels apply after the 9x9 response.
#include <cstdint>
#include <omp.h>

struct GroupMass { int face, group; double mass; };

static int collect(const int *neighbors, const double *weights, int positions,
                   const int *groups, GroupMass *out) {
    int count = 0;
    for (int i=0; i<81; ++i) {
        const int d=neighbors[i];
        if (d<0 || weights[i]==0.) continue;
        const int face=d/positions, group=groups[d%positions];
        int k=0;
        while (k<count && (out[k].face!=face || out[k].group!=group)) ++k;
        if (k==count) out[count++]={face,group,0.};
        out[k].mass+=weights[i];
    }
    return count;
}

extern "C" void rate_mass(int rows, int positions, int width, int threads,
        const uint32_t *pairs, const int *neighbors, const double *wa, const double *wb,
        const int *groups, const double *survival, double *mass) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int k=0; k<rows; ++k) {
        GroupMass left[81], right[81];
        const int na=collect(neighbors+int64_t(pairs[2LL*k])*81, wa+int64_t(k)*81, positions,groups,left);
        const int nb=collect(neighbors+int64_t(pairs[2LL*k+1])*81, wb+int64_t(k)*81, positions,groups,right);
        double sum[8]={};
        for (int i=0; i<na; ++i) for (int j=0; j<nb; ++j) {
            auto a=left[i],b=right[j];
            if (a.face==b.face) continue;
            if (a.face>b.face) {auto swap=a; a=b; b=swap;}
            const int64_t block=int64_t(b.face)*(b.face-1)/2+a.face;
            sum[((a.face+b.face)/2)%8]+=a.mass*b.mass*survival[(block*width+a.group)*width+b.group];
        }
        for (int s=0; s<8; ++s) mass[int64_t(s)*rows+k]=sum[s];
    }
}
