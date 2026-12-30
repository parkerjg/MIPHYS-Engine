// Materialize the v313 overlap on native source voxels. Reuse its detector
// acceptance and footprint enumeration, including periodic detector faces.
#include "miphys_angular_redistribution_v313.cpp"
#include <map>
#include <new>

using Emit = int (*)(uint64_t, const double *, int);
extern "C" int build_weights(uint32_t left, uint32_t right, const double *geo,
    const double *xs, int nx, const double *zs, int nz, int nt, int faces,
    const double *surface, const double *samples, int ns, const double *centres,
    const double *rule, const uint64_t *excluded, uint64_t ne,
    const double *t, int nv, Emit emit) {
    try {
        std::map<uint64_t, std::vector<double>> rows;
        const int n = nt * nz * faces;
        for (int end = 0; end < 2; ++end) {
            uint32_t moving = end ? right : left, other = end ? left : right;
            const double *j = geo + 4 + 3 * end;
            for (int s = 0; s < ns; ++s) {
                const double *q = samples + 3*s;
                double dx = j[0]*q[0] + j[1]*q[1], dz = j[1]*q[0] + j[2]*q[1];
                double ax=end?-dx:dx, bx=end?dx:0, az=end?-dz:dz, bz=end?dz:0;
                candidates(moving,nt,nz,faces,xs,nx,zs,surface,ax,bx,az,bz,
                    [&](uint32_t dest, double cx, double cz) {
                        if (!allowed(dest,other,nt,nz,centres,rule,excluded,ne,n)) return;
                        const uint64_t key = uint64_t(std::min(dest,other))*n + std::max(dest,other);
                        const uint64_t oriented = 2*key + (end ? left>dest : dest>right);
                        auto xx=tent(ax,bx,cx,surface[0]), zz=tent(az,bz,cz,surface[1]);
                        for (const auto& x: xx) for (const auto& z: zz) {
                            double lo=std::max(x.lo,z.lo), hi=std::min(x.hi,z.hi);
                            if (hi<=lo) continue;
                            const double *first=std::lower_bound(t,t+nv,lo);
                            const double *last=hi==1. ? t+nv : std::lower_bound(first,t+nv,hi);
                            if (last==first) continue;
                            auto& weight=rows[oriented];
                            if (weight.empty()) weight.resize(nv,0.);
                            for (auto p=first; p<last; ++p) {
                                double wx=std::max(0.,1.-std::abs(ax*(*p)+bx-cx)/surface[0]);
                                double wz=std::max(0.,1.-std::abs(az*(*p)+bz-cz)/surface[1]);
                                weight[p-t] += 0.5*q[2]*wx*wz;
                            }
                        }
                    });
            }
        }
        for (const auto& row: rows) if (emit(row.first,row.second.data(),nv)) return 1;
        return 0;
    } catch (const std::bad_alloc&) { return 2; }
}
