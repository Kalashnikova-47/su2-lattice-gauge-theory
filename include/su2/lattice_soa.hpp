#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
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
// Stores compact 1D row-shift tables over (y, z, t) (n_rows = vol / Lx entries,
// ~0.78 B/site at Lx=32 vs. 36 B/site in 4D AoS tables) to eliminate all integer
// division/modulo instructions from stencil inner loops.
struct LatticeSoA {
    int L[ND];
    int Lxh;
    int n_rows;
    int vol;
    int half_vol;
    std::size_t plane_stride;
    std::size_t total_doubles;
    double* data = nullptr;

    // Compact (y, z, t)-row navigation (axis index 0 -> y, 1 -> z, 2 -> t)
    std::vector<std::array<int, 3>> row_fwd;
    std::vector<std::array<int, 3>> row_bwd;
    std::vector<std::uint8_t> row_yzt_parity;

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

        build_row_tables();

        data = static_cast<double*>(
            ::operator new[](total_doubles * sizeof(double), std::align_val_t{64}));
        cold_start();  // Parallel static schedule performs NUMA first-touch page placement
    }

    void build_row_tables() {
        row_fwd.resize(static_cast<std::size_t>(n_rows));
        row_bwd.resize(static_cast<std::size_t>(n_rows));
        row_yzt_parity.resize(static_cast<std::size_t>(n_rows));

        for (int t = 0; t < L[3]; t++) {
            const int tp = (t + 1) % L[3];
            const int tm = (t - 1 + L[3]) % L[3];
            for (int z = 0; z < L[2]; z++) {
                const int zp = (z + 1) % L[2];
                const int zm = (z - 1 + L[2]) % L[2];
                for (int y = 0; y < L[1]; y++) {
                    const int yp = (y + 1) % L[1];
                    const int ym = (y - 1 + L[1]) % L[1];
                    const auto r = static_cast<std::size_t>(row_idx(y, z, t));
                    row_fwd[r] = {row_idx(yp, z, t), row_idx(y, zp, t), row_idx(y, z, tp)};
                    row_bwd[r] = {row_idx(ym, z, t), row_idx(y, zm, t), row_idx(y, z, tm)};
                    row_yzt_parity[r] = static_cast<std::uint8_t>((y + z + t) & 1);
                }
            }
        }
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
          total_doubles(other.total_doubles),
          row_fwd(other.row_fwd),
          row_bwd(other.row_bwd),
          row_yzt_parity(other.row_yzt_parity) {
        data = static_cast<double*>(
            ::operator new[](total_doubles * sizeof(double), std::align_val_t{64}));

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
          data(other.data),
          row_fwd(std::move(other.row_fwd)),
          row_bwd(std::move(other.row_bwd)),
          row_yzt_parity(std::move(other.row_yzt_parity)) {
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
            row_fwd = std::move(other.row_fwd);
            row_bwd = std::move(other.row_bwd);
            row_yzt_parity = std::move(other.row_yzt_parity);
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
        std::swap(row_fwd, other.row_fwd);
        std::swap(row_bwd, other.row_bwd);
        std::swap(row_yzt_parity, other.row_yzt_parity);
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

    inline int step_row_fwd(int row, int dir) const noexcept {
        return (dir == 0) ? row : row_fwd[static_cast<std::size_t>(row)][static_cast<std::size_t>(dir - 1)];
    }

    inline int step_row_bwd(int row, int dir) const noexcept {
        return (dir == 0) ? row : row_bwd[static_cast<std::size_t>(row)][static_cast<std::size_t>(dir - 1)];
    }

    inline int x_bit(int parity, int row) const noexcept {
        return parity ^ static_cast<int>(row_yzt_parity[static_cast<std::size_t>(row)]);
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

// Universal half-x index shift for x = 2*xh + bit under dx in {-1, 0, +1}.
inline int shifted_xh(int xh, int bit, int dx, int Lxh) noexcept {
    if (dx > 0) {
        return (bit == 0) ? xh : ((xh + 1 == Lxh) ? 0 : (xh + 1));
    } else if (dx < 0) {
        return (bit == 1) ? xh : ((xh == 0) ? (Lxh - 1) : (xh - 1));
    }
    return xh;
}

// Division-free scalar staple evaluation directly on LatticeSoA using row_fwd/row_bwd.
inline SU2 compute_staple_soa_row_site(const LatticeSoA& lat,
                                       int parity,
                                       int row,
                                       int xh,
                                       int mu) noexcept {
    const int q = 1 - parity;
    const int bit = lat.x_bit(parity, row);
    const int Lxh = lat.Lxh;

    const int row_pmu = lat.step_row_fwd(row, mu);
    const int dx_pmu = (mu == 0) ? +1 : 0;
    const int h_cur = row * Lxh + xh;
    const int h_pmu = row_pmu * Lxh + shifted_xh(xh, bit, dx_pmu, Lxh);

    SU2 K(0.0, 0.0, 0.0, 0.0);
    for (int nu = 0; nu < ND; nu++) {
        if (nu == mu) continue;

        const int row_pnu = lat.step_row_fwd(row, nu);
        const int row_mnu = lat.step_row_bwd(row, nu);
        const int row_pmu_mnu = lat.step_row_bwd(row_pmu, nu);

        const int dx_pnu = (nu == 0) ? +1 : 0;
        const int dx_mnu = (nu == 0) ? -1 : 0;

        const int h_pnu = row_pnu * Lxh + shifted_xh(xh, bit, dx_pnu, Lxh);
        const int h_mnu = row_mnu * Lxh + shifted_xh(xh, bit, dx_mnu, Lxh);
        const int h_pmu_mnu = row_pmu_mnu * Lxh + shifted_xh(xh, bit, dx_pmu + dx_mnu, Lxh);

        const SU2 F = mul(lat.load_link(q, nu, h_pmu),
                          mul(dag(lat.load_link(q, mu, h_pnu)),
                              dag(lat.load_link(parity, nu, h_cur))));

        const SU2 B = mul(dag(lat.load_link(parity, nu, h_pmu_mnu)),
                          mul(dag(lat.load_link(q, mu, h_mnu)),
                              lat.load_link(q, nu, h_mnu)));

        K = add(K, add(F, B));
    }
    return K;
}

inline SU2 compute_staple_soa_site(const LatticeSoA& lat,
                                   int parity,
                                   int y, int z, int t,
                                   int xh,
                                   int mu) noexcept {
    return compute_staple_soa_row_site(lat, parity, lat.row_idx(y, z, t), xh, mu);
}

}  // namespace su2
