// Matrix-free v309 scalar attenuation. Plane times are transient per batch.
// Use the complete detector-to-detector segment, including space beyond the
// emission FOV. Evaluate every interval by the v309 midpoint reference rule.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
using TimeList = std::vector<double>;
using Four = std::array<TimeList, 4>;
using Table = std::unordered_map<uint64_t, Four>;

struct Grid {
    const int32_t *dims;
    const double *low, *spacing, *edges;

    void planes(TimeList& times, int k, double a, double b) const {
        if (a == b) return;
        auto edge = edges;
        for (int j = 0; j < k; ++j) edge += dims[j] - 1;
        for (int i = 0; i < dims[k] - 1; ++i) {
            const double t = (edge[i] - a) / (b - a);
            if (t > 0 && t < 1) times.push_back(t);
        }
    }

    // Nodes on the regular ring are ordered by tangential and then axial
    // Gauss point. All four combinations of each factor are retained.
    const Four& cuts(Table& table, bool xy, uint32_t nz, uint32_t i, uint32_t j,
                     const double* a, const double* b) const {
        const uint64_t key = (uint64_t(xy ? i/nz : i%nz) << 32) | (xy ? j/nz : j%nz);
        auto entry = table.try_emplace(key);
        Four& rows = entry.first->second;
        if (entry.second) {
            for (int k = 0; k < 4; ++k) {
                const auto u = a + (k/2) * (xy ? 6 : 3);
                const auto v = b + (k%2) * (xy ? 6 : 3);
                if (xy) {
                    planes(rows[k], 0, u[0], v[0]);
                    planes(rows[k], 1, u[1], v[1]);
                } else {
                    planes(rows[k], 2, u[2], v[2]);
                }
                std::sort(rows[k].begin(), rows[k].end());
                rows[k].push_back(1.);
            }
        }
        return rows;
    }

    int cell(int k, double a, double d, double t) const {
        const double c = std::floor((a + t*d - low[k])/spacing[k]);
        return int(std::clamp(c, 0., double(dims[k]-1)));
    }

    double optical_depth(const TimeList& xy, const TimeList& z,
                         const double* a, const double* b, double length, const double* mu) const {
        const auto dx = b[0]-a[0], dy = b[1]-a[1], dz = b[2]-a[2];
        auto h = xy.begin(), v = z.begin();
        double prev = 0, tau = 0;
        while (prev < 1.) {
            const double t = *v < *h ? *v++ : *h++;
            if (t > prev) {
                const double mid = (prev + t)*.5;
                const uint64_t ix = cell(0, a[0], dx, mid);
                const uint64_t iy = cell(1, a[1], dy, mid);
                const uint64_t iz = cell(2, a[2], dz, mid);
                tau += mu[ix + dims[0]*(iy + dims[1]*iz)]*((t-prev)*length);
            }
            prev = t;
        }
        return tau;
    }
};
}

extern "C" int otf_factors(uint32_t n, uint32_t detectors, uint32_t nz,
                          const uint32_t* pairs, const double* nodes, const double* scales,
                          const int32_t* dims, const double* low, const double* spacing,
                          const double* edges, const double* mu, double* out) {
    if (!nz || !detectors || n > 4096) return 1;
    const Grid grid{dims, low, spacing, edges};
    try {
        Table trans, axial;
        for (uint32_t p = 0; p < n; ++p) {
            const uint32_t i = pairs[2*p], j = pairs[2*p+1];
            if (i >= j || j >= detectors) return 2;
            const auto a = nodes + uint64_t(i)*12, b = nodes + uint64_t(j)*12;
            const auto& xy = grid.cuts(trans, true, nz, i, j, a, b);
            const auto& z = grid.cuts(axial, false, nz, i, j, a, b);
            const auto scale = scales + p*32;
            double mean = 0;
            for (int q = 0; q < 16; ++q) {
                int l = q/4, r = q%4;
                double tau = grid.optical_depth(xy[2*(l/2) + r/2], z[2*(l%2) + r%2],
                                               a+3*l, b+3*r, scale[q], mu);
                mean += scale[16+q]*std::exp(-tau);
            }
            if (!std::isfinite(mean) || mean < 0 || mean > 1+1e-12) return 3;
            out[p] = std::min(1., mean);
        }
        return 0;
    } catch (...) {
        return 4;
    }
}
