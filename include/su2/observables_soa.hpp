#pragma once

#include <cstddef>
#include <omp.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "kernels_soa.hpp"
#include "lattice_soa.hpp"
#include "su2.hpp"

namespace su2 {

#if defined(__AVX2__)
namespace detail_obs_soa {

inline double hsum_v4(__m256d v) noexcept {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    const __m128d sh = _mm_unpackhi_pd(s2, s2);
    return _mm_cvtsd_f64(_mm_add_sd(s2, sh));
}

}  // namespace detail_obs_soa
#endif

// Division-free vectorized OpenMP plaquette measurement on LatticeSoA.
inline double measure_plaquette_soa(const LatticeSoA& lat) noexcept {
    double sum = 0.0;
    const double n_plaq = static_cast<double>(lat.vol) * static_cast<double>((ND * (ND - 1)) / 2);
    const int Lxh = lat.Lxh;

    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (int row = 0; row < lat.n_rows; row++) {
        double row_sum = 0.0;

        for (int parity = 0; parity < 2; parity++) {
            const int q = 1 - parity;
            const int bit = lat.x_bit(parity, row);

            for (int mu = 0; mu < ND - 1; mu++) {
                const int row_pmu = lat.step_row_fwd(row, mu);
                const int dx_pmu = (mu == 0) ? +1 : 0;
#if defined(__AVX2__)
                const auto pl_p_mu = detail_soa::get_const_planes(lat, parity, mu);
                const auto pl_q_mu = detail_soa::get_const_planes(lat, q, mu);
#endif

                for (int nu = mu + 1; nu < ND; nu++) {
                    const int row_pnu = lat.step_row_fwd(row, nu);
                    const int dx_pnu = (nu == 0) ? +1 : 0;
                    int xh = 0;

#if defined(__AVX2__)
                    const auto pl_p_nu = detail_soa::get_const_planes(lat, parity, nu);
                    const auto pl_q_nu = detail_soa::get_const_planes(lat, q, nu);
                    __m256d vsum = _mm256_setzero_pd();

                    for (; xh + 4 <= Lxh; xh += 4) {
                        const std::size_t h_cur = static_cast<std::size_t>(row) * static_cast<std::size_t>(Lxh) +
                                                  static_cast<std::size_t>(xh);
                        const auto u_mu_cur = detail_soa::load_unshifted_v4(pl_p_mu, h_cur);
                        const auto u_nu_pmu = detail_soa::load_from_planes_v4(pl_q_nu, row_pmu, xh, bit, dx_pmu, Lxh);
                        const auto u_mu_pnu = detail_soa::load_from_planes_v4(pl_q_mu, row_pnu, xh, bit, dx_pnu, Lxh);
                        const auto u_nu_cur = detail_soa::load_unshifted_v4(pl_p_nu, h_cur);

                        const auto F = detail_soa::mul_v4(
                            u_nu_pmu, detail_soa::mul_adagbdag_v4(u_mu_pnu, u_nu_cur));

                        const __m256d tr = _mm256_sub_pd(
                            _mm256_sub_pd(_mm256_mul_pd(u_mu_cur.q0, F.q0),
                                          _mm256_mul_pd(u_mu_cur.q1, F.q1)),
                            _mm256_add_pd(_mm256_mul_pd(u_mu_cur.q2, F.q2),
                                          _mm256_mul_pd(u_mu_cur.q3, F.q3)));
                        vsum = _mm256_add_pd(vsum, tr);
                    }
                    row_sum += detail_obs_soa::hsum_v4(vsum);
#endif

                    for (; xh < Lxh; xh++) {
                        const int h_cur = row * Lxh + xh;
                        const int h_pmu = row_pmu * Lxh + shifted_xh(xh, bit, dx_pmu, Lxh);
                        const int h_pnu = row_pnu * Lxh + shifted_xh(xh, bit, dx_pnu, Lxh);

                        const SU2 P = mul(lat.load_link(parity, mu, h_cur),
                                          mul(lat.load_link(q, nu, h_pmu),
                                              mul(dag(lat.load_link(q, mu, h_pnu)),
                                                  dag(lat.load_link(parity, nu, h_cur)))));
                        row_sum += P.q[0];
                    }
                }
            }
        }
        sum += row_sum;
    }
    return sum / n_plaq;
}

// Vectorized OpenMP Polyakov loop measurement on LatticeSoA.
inline double measure_polyakov_soa(const LatticeSoA& lat) noexcept {
    double sum = 0.0;
    const int Ly = lat.L[1];
    const int Lz = lat.L[2];
    const int Lt = lat.L[3];
    const int Lxh = lat.Lxh;
    const int n_spatial_rows = Ly * Lz;

#if defined(__AVX2__)
    const detail_soa::ConstPlanePtrs4 pl_t[2] = {
        detail_soa::get_const_planes(lat, 0, 3),
        detail_soa::get_const_planes(lat, 1, 3)
    };
#endif

    #pragma omp parallel for reduction(+:sum) schedule(static)
    for (int srow = 0; srow < n_spatial_rows; srow++) {
        const int y = srow % Ly;
        const int z = srow / Ly;
        double local_sum = 0.0;

        for (int p0 = 0; p0 < 2; p0++) {
            int xh = 0;

#if defined(__AVX2__)
            __m256d vsum = _mm256_setzero_pd();
            for (; xh + 4 <= Lxh; xh += 4) {
                const std::size_t h_t0 = static_cast<std::size_t>(lat.row_idx(y, z, 0)) * static_cast<std::size_t>(Lxh) +
                                         static_cast<std::size_t>(xh);
                detail_soa::SU2Vec4 loop = detail_soa::load_unshifted_v4(pl_t[p0], h_t0);

                for (int t = 1; t < Lt; t++) {
                    const int pt = (p0 + t) & 1;
                    const std::size_t h_t = static_cast<std::size_t>(lat.row_idx(y, z, t)) * static_cast<std::size_t>(Lxh) +
                                            static_cast<std::size_t>(xh);
                    const detail_soa::SU2Vec4 ut = detail_soa::load_unshifted_v4(pl_t[pt], h_t);
                    loop = detail_soa::mul_v4(loop, ut);
                }
                vsum = _mm256_add_pd(vsum, loop.q0);
            }
            local_sum += detail_obs_soa::hsum_v4(vsum);
#endif

            for (; xh < Lxh; xh++) {
                SU2 loop = lat.load_link(p0, 3, lat.row_idx(y, z, 0) * Lxh + xh);
                for (int t = 1; t < Lt; t++) {
                    const int pt = (p0 + t) & 1;
                    loop = mul(loop, lat.load_link(pt, 3, lat.row_idx(y, z, t) * Lxh + xh));
                }
                local_sum += loop.q[0];
            }
        }
        sum += local_sum;
    }

    return sum / static_cast<double>(lat.L[0] * Ly * Lz);
}

}  // namespace su2
