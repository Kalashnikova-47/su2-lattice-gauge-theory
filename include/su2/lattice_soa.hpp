#pragma once

#include <cassert>
#include <cstddef>
#include <cstring>
#include <new>
#include <omp.h>
#include <stdexcept>
#include <vector>

#include "lattice.hpp"
#include "rng.hpp"
#include "su2.hpp"

namespace su2 {

// Checkerboard-split Structure-of-Arrays (SoA) 4D SU(2) gauge field.
//
// Memory layout:
//   data[ ((parity * ND + mu) * 4 + comp) * plane_stride + h ]
// where:
//   parity in {0 (even), 1 (odd)},  mu in {0..3},  comp in {0..3},
//   row = y + Ly * (z + Lz * t) in [0, Ly*Lz*Lt),
//   xh  = x / 2 in [0, Lx/2),
//   h   = row * (Lx/2) + xh in [0, vol/2).
//
// Every (parity, mu, comp) plane is padded to a multiple of 8 doubles (64 bytes),
// guaranteeing cache-line alignment and contiguous unit-stride vector loads along xh.
// Eliminates the 36 B/site fwd/bwd/parity index tables completely.
struct LatticeSoA {
    int L[ND];
    int Lxh;
    int n_rows;
    int vol;
    int half_vol;
    std::size_t plane_stride;
    std::size_t total_doubles;
    double* data = nullptr;

    LatticeSoA(int Lx, int Ly, int Lz, int Lt) {
        if (Lx <= 0 || Ly <= 0 || Lz <= 0 || Lt <= 0 || (Lx % 2) != 0) {
            throw std::invalid_argument("LatticeSoA requires positive dimensions and even Lx");
        }
        L[0] = Lx;
        L[1] = Ly;
        L[2] = Lz;
        L[3] = Lt;
        Lxh = Lx / 2;
        n_rows = Ly * Lz * Lt;
        vol = Lx * Ly * Lz * Lt;
        half_vol = vol / 2;
        plane_stride = (static_cast<std::size_t>(half_vol) + 7ULL) & ~7ULL;
        total_doubles = 2ULL * ND * 4ULL * plane_stride;

        data = static_cast<double*>(
            ::operator new[](total_doubles * sizeof(double), std::align_val_t{64}));
        cold_start();  // Parallel static schedule performs NUMA first-touch page placement
    }

    ~LatticeSoA() {
        if (data) {
            ::operator delete[](data, std::align_val_t{64});
        }
    }

    LatticeSoA(const LatticeSoA& other)
        : L{other.L[0], other.L[1], other.L[2], other.L[3]},
          Lxh(other.Lxh),
          n_rows(other.n_rows),
          vol(other.vol),
          half_vol(other.half_vol),
          plane_stride(other.plane_stride),
          total_doubles(other.total_doubles) {
        data = static_cast<double*>(
            ::operator new[](total_doubles * sizeof(double), std::align_val_t{64}));

        // Preserve NUMA first-touch affinity across rows during copy
        #pragma omp parallel for schedule(static)
        for (int row = 0; row < n_rows; row++) {
            const std::size_t offset = static_cast<std::size_t>(row) * static_cast<std::size_t>(Lxh);
            const std::size_t bytes = static_cast<std::size_t>(Lxh) * sizeof(double);
            for (int p = 0; p < 2; p++) {
                for (int mu = 0; mu < ND; mu++) {
                    for (int c = 0; c < 4; c++) {
                        std::memcpy(plane(p, mu, c) + offset,
                                    other.plane(p, mu, c) + offset,
                                    bytes);
                    }
                }
            }
        }
    }

    LatticeSoA& operator=(const LatticeSoA& other) {
        if (this == &other) return *this;
        LatticeSoA tmp(other);
        swap(tmp);
        return *this;
    }

    LatticeSoA(LatticeSoA&& other) noexcept
        : L{other.L[0], other.L[1], other.L[2], other.L[3]},
          Lxh(other.Lxh),
          n_rows(other.n_rows),
          vol(other.vol),
          half_vol(other.half_vol),
          plane_stride(other.plane_stride),
          total_doubles(other.total_doubles),
          data(other.data) {
        other.data = nullptr;
    }

    LatticeSoA& operator=(LatticeSoA&& other) noexcept {
        if (this != &other) {
            if (data) ::operator delete[](data, std::align_val_t{64});
            for (int i = 0; i < ND; i++) L[i] = other.L[i];
            Lxh = other.Lxh;
            n_rows = other.n_rows;
            vol = other.vol;
            half_vol = other.half_vol;
            plane_stride = other.plane_stride;
            total_doubles = other.total_doubles;
            data = other.data;
            other.data = nullptr;
        }
        return *this;
    }

    void swap(LatticeSoA& other) noexcept {
        for (int i = 0; i < ND; i++) std::swap(L[i], other.L[i]);
        std::swap(Lxh, other.Lxh);
        std::swap(n_rows, other.n_rows);
        std::swap(vol, other.vol);
        std::swap(half_vol, other.half_vol);
        std::swap(plane_stride, other.plane_stride);
        std::swap(total_doubles, other.total_doubles);
        std::swap(data, other.data);
    }

    inline double* plane(int parity, int mu, int comp) noexcept {
        return data + (((parity * ND + mu) * 4 + comp) * plane_stride);
    }

    inline const double* plane(int parity, int mu, int comp) const noexcept {
        return data + (((parity * ND + mu) * 4 + comp) * plane_stride);
    }

    inline int row_idx(int y, int z, int t) const noexcept {
        return y + L[1] * (z + L[2] * t);
    }

    inline SU2 load_link(int parity, int mu, int h) const noexcept {
        return {
            plane(parity, mu, 0)[h],
            plane(parity, mu, 1)[h],
            plane(parity, mu, 2)[h],
            plane(parity, mu, 3)[h]
        };
    }

    inline void store_link(int parity, int mu, int h, const SU2& U) noexcept {
        plane(parity, mu, 0)[h] = U.q[0];
        plane(parity, mu, 1)[h] = U.q[1];
        plane(parity, mu, 2)[h] = U.q[2];
        plane(parity, mu, 3)[h] = U.q[3];
    }

    // Parallel NUMA first-touch cold start matching the sweep's static row schedule.
    void cold_start() noexcept {
        #pragma omp parallel for schedule(static)
        for (int row = 0; row < n_rows; row++) {
            const int h0 = row * Lxh;
            for (int p = 0; p < 2; p++) {
                for (int mu = 0; mu < ND; mu++) {
                    double* q0 = plane(p, mu, 0) + h0;
                    double* q1 = plane(p, mu, 1) + h0;
                    double* q2 = plane(p, mu, 2) + h0;
                    double* q3 = plane(p, mu, 3) + h0;
                    for (int xh = 0; xh < Lxh; xh++) {
                        q0[xh] = 1.0;
                        q1[xh] = 0.0;
                        q2[xh] = 0.0;
                        q3[xh] = 0.0;
                    }
                }
            }
        }
    }

    // Parallel hot start using per-thread RNG pool.
    template <typename AlignedRNGVec>
    void hot_start_parallel(AlignedRNGVec& rngs) noexcept {
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            auto& rng = rngs[static_cast<std::size_t>(tid)];

            #pragma omp for schedule(static)
            for (int row = 0; row < n_rows; row++) {
                const int h0 = row * Lxh;
                for (int p = 0; p < 2; p++) {
                    for (int mu = 0; mu < ND; mu++) {
                        for (int xh = 0; xh < Lxh; xh++) {
                            store_link(p, mu, h0 + xh, random_su2(rng));
                        }
                    }
                }
            }
        }
    }

    template <typename RNG>
    void hot_start_serial(RNG& rng) {
        for (int t = 0; t < L[3]; t++) {
            for (int z = 0; z < L[2]; z++) {
                for (int y = 0; y < L[1]; y++) {
                    const int r = row_idx(y, z, t);
                    for (int x = 0; x < L[0]; x++) {
                        const int p = (x + y + z + t) & 1;
                        const int h = r * Lxh + (x >> 1);
                        for (int mu = 0; mu < ND; mu++) {
                            store_link(p, mu, h, random_su2(rng));
                        }
                    }
                }
            }
        }
    }

    static LatticeSoA from_aos(const Lattice& aos) {
        LatticeSoA soa(aos.L[0], aos.L[1], aos.L[2], aos.L[3]);
        for (int t = 0; t < aos.L[3]; t++) {
            for (int z = 0; z < aos.L[2]; z++) {
                for (int y = 0; y < aos.L[1]; y++) {
                    const int r = soa.row_idx(y, z, t);
                    for (int x = 0; x < aos.L[0]; x++) {
                        const int p = (x + y + z + t) & 1;
                        const int h = r * soa.Lxh + (x >> 1);
                        const int s = aos.site_idx(x, y, z, t);
                        for (int mu = 0; mu < ND; mu++) {
                            soa.store_link(p, mu, h, aos.U(s, mu));
                        }
                    }
                }
            }
        }
        return soa;
    }

    Lattice to_aos() const {
        Lattice aos(L[0], L[1], L[2], L[3]);
        for (int t = 0; t < L[3]; t++) {
            for (int z = 0; z < L[2]; z++) {
                for (int y = 0; y < L[1]; y++) {
                    const int r = row_idx(y, z, t);
                    for (int x = 0; x < L[0]; x++) {
                        const int p = (x + y + z + t) & 1;
                        const int h = r * Lxh + (x >> 1);
                        const int s = aos.site_idx(x, y, z, t);
                        for (int mu = 0; mu < ND; mu++) {
                            aos.U(s, mu) = load_link(p, mu, h);
                        }
                    }
                }
            }
        }
        return aos;
    }
};

// Helper computing shifted (y, z, t) row index for step (+delta_dir1, +delta_dir2).
inline int shifted_row_idx(const LatticeSoA& lat,
                           int y, int z, int t,
                           int dir1, int delta1,
                           int dir2 = -1, int delta2 = 0) noexcept {
    int c[4] = {0, y, z, t};
    if (dir1 > 0) c[dir1] = (c[dir1] + delta1 + lat.L[dir1]) % lat.L[dir1];
    if (dir2 > 0) c[dir2] = (c[dir2] + delta2 + lat.L[dir2]) % lat.L[dir2];
    return lat.row_idx(c[1], c[2], c[3]);
}

// Universal half-x index shift for x = 2*xh + bit under dx in {-1, 0, +1}.
inline int shifted_xh(int xh, int bit, int dx, int Lxh) noexcept {
    if (dx > 0) {
        return (bit == 0) ? xh : ((xh + 1 == Lxh) ? 0 : (xh + 1));
    } else if (dx < 0) {
        return (bit == 1) ? xh : ((xh == 0) ? (Lxh - 1) : (xh - 1));
    }
    return xh;
}

// Scalar reference staple evaluation directly on LatticeSoA (table-free stencil).
inline SU2 compute_staple_soa_site(const LatticeSoA& lat,
                                   int parity,
                                   int y, int z, int t,
                                   int xh,
                                   int mu) noexcept {
    const int q = 1 - parity;
    const int bit = (parity + y + z + t) & 1;
    const int Lxh = lat.Lxh;

    const int row_cur = lat.row_idx(y, z, t);
    const int row_pmu = shifted_row_idx(lat, y, z, t, mu, +1);
    const int xh_pmu = shifted_xh(xh, bit, (mu == 0) ? +1 : 0, Lxh);
    const int h_cur = row_cur * Lxh + xh;
    const int h_pmu = row_pmu * Lxh + xh_pmu;

    SU2 K(0.0, 0.0, 0.0, 0.0);
    for (int nu = 0; nu < ND; nu++) {
        if (nu == mu) continue;

        const int row_pnu = shifted_row_idx(lat, y, z, t, nu, +1);
        const int row_mnu = shifted_row_idx(lat, y, z, t, nu, -1);
        const int row_pmu_mnu = shifted_row_idx(lat, y, z, t, mu, +1, nu, -1);

        const int xh_pnu = shifted_xh(xh, bit, (nu == 0) ? +1 : 0, Lxh);
        const int xh_mnu = shifted_xh(xh, bit, (nu == 0) ? -1 : 0, Lxh);
        const int dx_diag = ((mu == 0) ? +1 : 0) + ((nu == 0) ? -1 : 0);
        const int xh_pmu_mnu = shifted_xh(xh, bit, dx_diag, Lxh);

        const int h_pnu = row_pnu * Lxh + xh_pnu;
        const int h_mnu = row_mnu * Lxh + xh_mnu;
        const int h_pmu_mnu = row_pmu_mnu * Lxh + xh_pmu_mnu;

        // Forward staple: U_nu(s+mu) [parity q] * U_mu^dag(s+nu) [parity q] * U_nu^dag(s) [parity p]
        const SU2 F = mul(lat.load_link(q, nu, h_pmu),
                          mul(dag(lat.load_link(q, mu, h_pnu)),
                              dag(lat.load_link(parity, nu, h_cur))));

        // Backward staple: U_nu^dag(s+mu-nu) [parity p] * U_mu^dag(s-nu) [parity q] * U_nu(s-nu) [parity q]
        const SU2 B = mul(dag(lat.load_link(parity, nu, h_pmu_mnu)),
                          mul(dag(lat.load_link(q, mu, h_mnu)),
                              lat.load_link(q, nu, h_mnu)));

        K = add(K, add(F, B));
    }
    return K;
}

}  // namespace su2
