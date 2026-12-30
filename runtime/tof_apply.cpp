// Evaluate the existing saved-event timing kernel one LOR at a time.
// Identical native voxels and probabilities are used for both directions.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" int timing311(const void*,const void*,const double*,const double*,const uint8_t*,const uint8_t*,uint64_t,
 const double*,const int32_t*,const uint32_t*,uint32_t,const double*,const int32_t*,const int32_t*,const uint32_t*,
 uint32_t,const double*,uint32_t,double,double*);

extern "C" int project311(int rows,int width,int base,int subset,int back,int threads,uint64_t nv,double fwhm,
 const uint8_t* xy,const uint8_t* z,const double* xt,const double* zt,const uint8_t* axes,const int32_t* grid,
 const double* bore,const int32_t* emission,const int32_t* offset,const double* edges,const uint64_t* family,
 const uint8_t* orders,const double* scales,const uint64_t* exceptions,const uint32_t* overrides,
 const uint64_t* ptr,const uint32_t* native,const uint32_t* voxel,const double* weights,const double* att,
 const uint8_t* masks,const double* image,double* lines,double* work,int stride) {
    int error=0;
    #pragma omp parallel num_threads(threads) reduction(min:error)
    {
        std::vector<double> prob;
        double* local=work+uint64_t(omp_get_thread_num())*nv;
        #pragma omp for schedule(static)
        for(int r=0;r<rows;r++) {
            int row=base+r;
            uint64_t first=ptr[r], n=ptr[r+1]-first;
            if(!n || (subset!=8 && !(masks[row]&(1<<subset))))continue;
            if(n>65536 || n*width>8388608){error=-25;continue;}
            prob.resize(n*width);
            auto f=family+4*uint64_t(r);
            int rc=timing311(xy+128*f[0],z+64*f[1],xt,zt,axes,orders+f[2],f[3],
                scales+32*uint64_t(r),grid,overrides+2*exceptions[r],exceptions[r+1]-exceptions[r],
                bore+8*f[0],emission,offset,native+first,n,edges,width,fwhm,prob.data());
            if(rc){error=std::min(error,rc);continue;}
            for(uint64_t j=0;j<n;j++) {
                auto col=voxel[first+j]; double g=weights[first+j]*att[row];
                const double* p=prob.data()+j*width;
                if(back){
                    double sum=0.;
                    for(int t=0;t<width;t++)sum+=p[t]*lines[uint64_t(t)*stride+row];
                    local[col]+=g*sum;
                }else{
                    double value=g*image[col];
                    for(int t=0;t<width;t++)lines[uint64_t(t)*stride+row]+=value*p[t];
                }
            }
        }
    }
    return error;
}
