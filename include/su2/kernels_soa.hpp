#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <omp.h>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "kernels.hpp"
#include "lattice_soa.hpp"
#include "rng.hpp"
#include "su2.hpp"

namespace su2 {

namespace detail_soa {

struct PlanePtrs4 {
    double* q0;
    double* q1;
    double* q2;
    double* q3;
};

struct ConstPlanePtrs4 {
    const double* q0;
    const double* q1;
    const double* q2;
    const double* q3;
};

inline PlanePtrs4 get_planes(LatticeSoA& lat, int parity, int mu) noexcept {
    return {lat.plane(parity, mu, 0), lat.plane(parity, mu, 1),
            lat.plane(parity, mu, 2), lat.plane(parity, mu, 3)};
}

inline ConstPlanePtrs4 get_const_planes(const LatticeSoA& lat, int parity, int mu) noexcept {
    return {lat.plane(parity, mu, 0), lat.plane(parity, mu, 1),
            lat.plane(parity, mu, 2), lat.plane(parity, mu, 3)};
}

inline SU2 su2_heatbath_fast(const SU2& K, double beta, Xoshiro256PlusPlus& rng) noexcept {
    constexpr double KP_CROSSOVER_K = 1.5;

    const double a2 = norm2(K);
    if (a2 < 1e-28) return random_su2(rng);
    const double a = std::sqrt(a2);
    const double inv_a = 1.0 / a;
    const SU2 V(K.q[0] * inv_a, K.q[1] * inv_a, K.q[2] * inv_a, K.q[3] * inv_a);
    const double k = beta * a;

    if (k < 1e-8) return mul(random_su2(rng), dag(V));

    double w0;
    if (k > KP_CROSSOVER_K) {
        const double inv_2k = 0.5 / k;
        for (;;) {
            double v1, v2, s;
            do {
                v1 = 2.0 * rng.uniform01() - 1.0;
                v2 = 2.0 * rng.uniform01() - 1.0;
                s = v1 * v1 + v2 * v2;
            } while (s >= 1.0 || s == 0.0);

            const double u1 = rng.uniform_open01();
            const double lambda_sq = -(std::log(u1) + (v1 * v1 / s) * std::log(s)) * inv_2k;
            const double u4 = rng.uniform01();
            if (u4 * u4 + lambda_sq <= 1.0) {
                w0 = 1.0 - 2.0 * lambda_sq;
                break;
            }
        }
    } else {
        const double exp_m2k = std::exp(-2.0 * k);
        for (;;) {
            const double u1 = rng.uniform_open01();
            w0 = 1.0 + std::log(exp_m2k + (1.0 - exp_m2k) * u1) / k;
            const double r2 = rng.uniform01();
            if (r2 * r2 <= std::max(0.0, 1.0 - w0 * w0)) {
                break;
            }
        }
    }

    const double r = std::sqrt(std::max(0.0, 1.0 - w0 * w0));
    double u1, u2, s;
    do {
        u1 = 2.0 * rng.uniform01() - 1.0;
        u2 = 2.0 * rng.uniform01() - 1.0;
        s = u1 * u1 + u2 * u2;
    } while (s >= 1.0);

    const double factor = 2.0 * r * std::sqrt(1.0 - s);
    const SU2 W(w0, u1 * factor, u2 * factor, r * (1.0 - 2.0 * s));
    SU2 U = mul(W, dag(V));
    const double inv_n = 0.5 * (3.0 - norm2(U));
    U.q[0] *= inv_n;
    U.q[1] *= inv_n;
    U.q[2] *= inv_n;
    U.q[3] *= inv_n;
    return U;
}

#if defined(__AVX2__)

struct SU2Vec4 {
    __m256d q0, q1, q2, q3;
};

inline SU2Vec4 add_v4(const SU2Vec4& A, const SU2Vec4& B) noexcept {
    return {_mm256_add_pd(A.q0, B.q0),
            _mm256_add_pd(A.q1, B.q1),
            _mm256_add_pd(A.q2, B.q2),
            _mm256_add_pd(A.q3, B.q3)};
}

inline SU2Vec4 mul_v4(const SU2Vec4& A, const SU2Vec4& B) noexcept {
    const __m256d c0 = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q0, B.q0), _mm256_mul_pd(A.q1, B.q1)),
        _mm256_add_pd(_mm256_mul_pd(A.q2, B.q2), _mm256_mul_pd(A.q3, B.q3)));

    const __m256d c1 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q1), _mm256_mul_pd(B.q0, A.q1)),
        _mm256_sub_pd(_mm256_mul_pd(A.q2, B.q3), _mm256_mul_pd(A.q3, B.q2)));

    const __m256d c2 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q2), _mm256_mul_pd(B.q0, A.q2)),
        _mm256_sub_pd(_mm256_mul_pd(A.q3, B.q1), _mm256_mul_pd(A.q1, B.q3)));

    const __m256d c3 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q3), _mm256_mul_pd(B.q0, A.q3)),
        _mm256_sub_pd(_mm256_mul_pd(A.q1, B.q2), _mm256_mul_pd(A.q2, B.q1)));

    return {c0, c1, c2, c3};
}

// Fused A * B^dag (avoids 3 negation instructions per dagger!)
inline SU2Vec4 mul_abdag_v4(const SU2Vec4& A, const SU2Vec4& B) noexcept {
    const __m256d c0 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q0), _mm256_mul_pd(A.q1, B.q1)),
        _mm256_add_pd(_mm256_mul_pd(A.q2, B.q2), _mm256_mul_pd(A.q3, B.q3)));

    const __m256d c1 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_mul_pd(B.q0, A.q1), _mm256_mul_pd(A.q0, B.q1)),
        _mm256_sub_pd(_mm256_mul_pd(A.q3, B.q2), _mm256_mul_pd(A.q2, B.q3)));

    const __m256d c2 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_mul_pd(B.q0, A.q2), _mm256_mul_pd(A.q0, B.q2)),
        _mm256_sub_pd(_mm256_mul_pd(A.q1, B.q3), _mm256_mul_pd(A.q3, B.q1)));

    const __m256d c3 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_mul_pd(B.q0, A.q3), _mm256_mul_pd(A.q0, B.q3)),
        _mm256_sub_pd(_mm256_mul_pd(A.q2, B.q1), _mm256_mul_pd(A.q1, B.q2)));

    return {c0, c1, c2, c3};
}

// Fused A^dag * B
inline SU2Vec4 mul_adagb_v4(const SU2Vec4& A, const SU2Vec4& B) noexcept {
    const __m256d c0 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q0), _mm256_mul_pd(A.q1, B.q1)),
        _mm256_add_pd(_mm256_mul_pd(A.q2, B.q2), _mm256_mul_pd(A.q3, B.q3)));

    const __m256d c1 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q0, B.q1), _mm256_mul_pd(B.q0, A.q1)),
        _mm256_sub_pd(_mm256_mul_pd(A.q3, B.q2), _mm256_mul_pd(A.q2, B.q3)));

    const __m256d c2 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q0, B.q2), _mm256_mul_pd(B.q0, A.q2)),
        _mm256_sub_pd(_mm256_mul_pd(A.q1, B.q3), _mm256_mul_pd(A.q3, B.q1)));

    const __m256d c3 = _mm256_add_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q0, B.q3), _mm256_mul_pd(B.q0, A.q3)),
        _mm256_sub_pd(_mm256_mul_pd(A.q2, B.q1), _mm256_mul_pd(A.q1, B.q2)));

    return {c0, c1, c2, c3};
}

// Fused A^dag * B^dag = (B * A)^dag
inline SU2Vec4 mul_adagbdag_v4(const SU2Vec4& A, const SU2Vec4& B) noexcept {
    const __m256d c0 = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q0, B.q0), _mm256_mul_pd(A.q1, B.q1)),
        _mm256_add_pd(_mm256_mul_pd(A.q2, B.q2), _mm256_mul_pd(A.q3, B.q3)));

    const __m256d c1 = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q2, B.q3), _mm256_mul_pd(A.q3, B.q2)),
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q1), _mm256_mul_pd(B.q0, A.q1)));

    const __m256d c2 = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q3, B.q1), _mm256_mul_pd(A.q1, B.q3)),
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q2), _mm256_mul_pd(B.q0, A.q2)));

    const __m256d c3 = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(A.q1, B.q2), _mm256_mul_pd(A.q2, B.q1)),
        _mm256_add_pd(_mm256_mul_pd(A.q0, B.q3), _mm256_mul_pd(B.q0, A.q3)));

    return {c0, c1, c2, c3};
}

inline __m256d load_pencil_v4(const double* row_ptr,
                              int xh,
                              int bit,
                              int dx,
                              int Lxh) noexcept {
    if (dx > 0) {
        if (bit == 0) return _mm256_loadu_pd(row_ptr + xh);
        if (xh + 4 < Lxh) return _mm256_loadu_pd(row_ptr + xh + 1);
        return _mm256_set_pd(row_ptr[0], row_ptr[xh + 3], row_ptr[xh + 2], row_ptr[xh + 1]);
    } else if (dx < 0) {
        if (bit == 1) return _mm256_loadu_pd(row_ptr + xh);
        if (xh >= 1) return _mm256_loadu_pd(row_ptr + xh - 1);
        return _mm256_set_pd(row_ptr[2], row_ptr[1], row_ptr[0], row_ptr[Lxh - 1]);
    }
    return _mm256_loadu_pd(row_ptr + xh);
}

inline SU2Vec4 load_from_planes_v4(const ConstPlanePtrs4& pl,
                                   int row,
                                   int xh,
                                   int bit,
                                   int dx,
                                   int Lxh) noexcept {
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(Lxh);
    return {
        load_pencil_v4(pl.q0 + base, xh, bit, dx, Lxh),
        load_pencil_v4(pl.q1 + base, xh, bit, dx, Lxh),
        load_pencil_v4(pl.q2 + base, xh, bit, dx, Lxh),
        load_pencil_v4(pl.q3 + base, xh, bit, dx, Lxh)
    };
}

inline SU2Vec4 load_unshifted_v4(const ConstPlanePtrs4& pl, std::size_t h) noexcept {
    return {
        _mm256_loadu_pd(pl.q0 + h),
        _mm256_loadu_pd(pl.q1 + h),
        _mm256_loadu_pd(pl.q2 + h),
        _mm256_loadu_pd(pl.q3 + h)
    };
}

inline void store_to_planes_v4(const PlanePtrs4& pl, std::size_t h, const SU2Vec4& U) noexcept {
    _mm256_storeu_pd(pl.q0 + h, U.q0);
    _mm256_storeu_pd(pl.q1 + h, U.q1);
    _mm256_storeu_pd(pl.q2 + h, U.q2);
    _mm256_storeu_pd(pl.q3 + h, U.q3);
}

// Division-free row stencil populated via O(1) L1-resident row_fwd/row_bwd lookups.
struct FastRowStencil {
    int row_cur;
    int row_pmu;
    int dx_pmu;
    int row_pnu[3];
    int row_mnu[3];
    int row_pmu_mnu[3];
    int dx_pnu[3];
    int dx_mnu[3];
    int dx_diag[3];
};

inline FastRowStencil make_fast_row_stencil(const LatticeSoA& lat,
                                            int row,
                                            int mu,
                                            const int nu_list[3]) noexcept {
    FastRowStencil st{};
    st.row_cur = row;
    st.row_pmu = lat.step_row_fwd(row, mu);
    st.dx_pmu = (mu == 0) ? +1 : 0;

    for (int k = 0; k < 3; k++) {
        const int nu = nu_list[k];
        st.row_pnu[k] = lat.step_row_fwd(row, nu);
        st.row_mnu[k] = lat.step_row_bwd(row, nu);
        st.row_pmu_mnu[k] = lat.step_row_bwd(st.row_pmu, nu);
        st.dx_pnu[k] = (nu == 0) ? +1 : 0;
        st.dx_mnu[k] = (nu == 0) ? -1 : 0;
        st.dx_diag[k] = st.dx_pmu + st.dx_mnu[k];
    }
    return st;
}

inline SU2Vec4 compute_staple_fast_v4(const ConstPlanePtrs4& pl_q_mu,
                                      const ConstPlanePtrs4 pl_p_nu[3],
                                      const ConstPlanePtrs4 pl_q_nu[3],
                                      int Lxh,
                                      int bit,
                                      int xh,
                                      const FastRowStencil& st) noexcept {
    const std::size_t h_cur = static_cast<std::size_t>(st.row_cur) * static_cast<std::size_t>(Lxh) +
                              static_cast<std::size_t>(xh);
    SU2Vec4 K{_mm256_setzero_pd(), _mm256_setzero_pd(),
              _mm256_setzero_pd(), _mm256_setzero_pd()};

    for (int k = 0; k < 3; k++) {
        // Forward: U_nu(s+mu) * (U_mu^dag(s+nu) * U_nu^dag(s))
        const SU2Vec4 u_nu_pmu = load_from_planes_v4(pl_q_nu[k], st.row_pmu, xh, bit, st.dx_pmu, Lxh);
        const SU2Vec4 u_mu_pnu = load_from_planes_v4(pl_q_mu, st.row_pnu[k], xh, bit, st.dx_pnu[k], Lxh);
        const SU2Vec4 u_nu_cur = load_unshifted_v4(pl_p_nu[k], h_cur);
        const SU2Vec4 F = mul_v4(u_nu_pmu, mul_adagbdag_v4(u_mu_pnu, u_nu_cur));

        // Backward: U_nu^dag(s+mu-nu) * (U_mu^dag(s-nu) * U_nu(s-nu))
        const SU2Vec4 u_nu_diag = load_from_planes_v4(pl_p_nu[k], st.row_pmu_mnu[k], xh, bit, st.dx_diag[k], Lxh);
        const SU2Vec4 u_mu_mnu = load_from_planes_v4(pl_q_mu, st.row_mnu[k], xh, bit, st.dx_mnu[k], Lxh);
        const SU2Vec4 u_nu_mnu = load_from_planes_v4(pl_q_nu[k], st.row_mnu[k], xh, bit, st.dx_mnu[k], Lxh);
        const SU2Vec4 B = mul_adagb_v4(u_nu_diag, mul_adagb_v4(u_mu_mnu, u_nu_mnu));

        K = add_v4(K, add_v4(F, B));
    }
    return K;
}

// Fast 4-site Householder overrelaxation with first-order Newton-Raphson unitarity
// polish 0.5*(3 - n^2), avoiding vsqrtpd + vdivpd while exact to O(eps^2) < 1e-28.
inline SU2Vec4 overrelax_v4(const SU2Vec4& U, const SU2Vec4& K) noexcept {
    const __m256d a2 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(K.q0, K.q0), _mm256_mul_pd(K.q1, K.q1)),
        _mm256_add_pd(_mm256_mul_pd(K.q2, K.q2), _mm256_mul_pd(K.q3, K.q3)));

    const __m256d valid = _mm256_cmp_pd(a2, _mm256_set1_pd(1e-28), _CMP_GT_OQ);
    const __m256d safe_a2 = _mm256_blendv_pd(_mm256_set1_pd(1.0), a2, valid);

    const __m256d dot = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(U.q0, K.q0), _mm256_mul_pd(U.q1, K.q1)),
        _mm256_add_pd(_mm256_mul_pd(U.q2, K.q2), _mm256_mul_pd(U.q3, K.q3)));

    const __m256d scale = _mm256_div_pd(_mm256_add_pd(dot, dot), safe_a2);
    const __m256d zero = _mm256_setzero_pd();

    __m256d p0 = _mm256_sub_pd(_mm256_mul_pd(scale, K.q0), U.q0);
    __m256d p1 = _mm256_sub_pd(_mm256_sub_pd(zero, _mm256_mul_pd(scale, K.q1)), U.q1);
    __m256d p2 = _mm256_sub_pd(_mm256_sub_pd(zero, _mm256_mul_pd(scale, K.q2)), U.q2);
    __m256d p3 = _mm256_sub_pd(_mm256_sub_pd(zero, _mm256_mul_pd(scale, K.q3)), U.q3);

    const __m256d n2 = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(p0, p0), _mm256_mul_pd(p1, p1)),
        _mm256_add_pd(_mm256_mul_pd(p2, p2), _mm256_mul_pd(p3, p3)));
    const __m256d inv_n = _mm256_mul_pd(_mm256_set1_pd(0.5),
                                        _mm256_sub_pd(_mm256_set1_pd(3.0), n2));

    p0 = _mm256_blendv_pd(U.q0, _mm256_mul_pd(p0, inv_n), valid);
    p1 = _mm256_blendv_pd(U.q1, _mm256_mul_pd(p1, inv_n), valid);
    p2 = _mm256_blendv_pd(U.q2, _mm256_mul_pd(p2, inv_n), valid);
    p3 = _mm256_blendv_pd(U.q3, _mm256_mul_pd(p3, inv_n), valid);

    return {p0, p1, p2, p3};
}

#endif  // defined(__AVX2__)

inline void update_parity_mu_heatbath_row(LatticeSoA& lat,
                                          int parity,
                                          int mu,
                                          int row,
                                          double beta,
                                          Xoshiro256PlusPlus& rng
#if defined(__AVX2__)
                                          ,
                                          const int nu_list[3],
                                          const PlanePtrs4& pl_p_mu,
                                          const ConstPlanePtrs4& pl_q_mu,
                                          const ConstPlanePtrs4 pl_p_nu[3],
                                          const ConstPlanePtrs4 pl_q_nu[3]
#endif
                                          ) noexcept {
    const int Lxh = lat.Lxh;
    int xh = 0;

#if defined(__AVX2__)
    const int bit = lat.x_bit(parity, row);
    const FastRowStencil st = make_fast_row_stencil(lat, row, mu, nu_list);
    alignas(32) double k0[4], k1[4], k2[4], k3[4];
    alignas(32) double u0[4], u1[4], u2[4], u3[4];

    for (; xh + 4 <= Lxh; xh += 4) {
        const SU2Vec4 K = compute_staple_fast_v4(pl_q_mu, pl_p_nu, pl_q_nu, Lxh, bit, xh, st);
        _mm256_store_pd(k0, K.q0);
        _mm256_store_pd(k1, K.q1);
        _mm256_store_pd(k2, K.q2);
        _mm256_store_pd(k3, K.q3);

        for (int lane = 0; lane < 4; lane++) {
            const SU2 U_new = su2_heatbath_fast({k0[lane], k1[lane], k2[lane], k3[lane]}, beta, rng);
            u0[lane] = U_new.q[0];
            u1[lane] = U_new.q[1];
            u2[lane] = U_new.q[2];
            u3[lane] = U_new.q[3];
        }

        const std::size_t h = static_cast<std::size_t>(row) * static_cast<std::size_t>(Lxh) +
                              static_cast<std::size_t>(xh);
        store_to_planes_v4(pl_p_mu, h,
                           {_mm256_load_pd(u0), _mm256_load_pd(u1),
                            _mm256_load_pd(u2), _mm256_load_pd(u3)});
    }
#endif

    const int h_base = row * Lxh;
    for (; xh < Lxh; xh++) {
        const SU2 K = compute_staple_soa_row_site(lat, parity, row, xh, mu);
        lat.store_link(parity, mu, h_base + xh, su2_heatbath_fast(K, beta, rng));
    }
}

inline void update_parity_mu_overrelax_row(LatticeSoA& lat,
                                           int parity,
                                           int mu,
                                           int row
#if defined(__AVX2__)
                                           ,
                                           const int nu_list[3],
                                           const PlanePtrs4& pl_p_mu,
                                           const ConstPlanePtrs4& pl_cp_mu,
                                           const ConstPlanePtrs4& pl_q_mu,
                                           const ConstPlanePtrs4 pl_p_nu[3],
                                           const ConstPlanePtrs4 pl_q_nu[3]
#endif
                                           ) noexcept {
    const int Lxh = lat.Lxh;
    int xh = 0;

#if defined(__AVX2__)
    const int bit = lat.x_bit(parity, row);
    const FastRowStencil st = make_fast_row_stencil(lat, row, mu, nu_list);
    for (; xh + 4 <= Lxh; xh += 4) {
        const std::size_t h = static_cast<std::size_t>(row) * static_cast<std::size_t>(Lxh) +
                              static_cast<std::size_t>(xh);
        const SU2Vec4 K = compute_staple_fast_v4(pl_q_mu, pl_p_nu, pl_q_nu, Lxh, bit, xh, st);
        const SU2Vec4 U = load_unshifted_v4(pl_cp_mu, h);
        const SU2Vec4 U_new = overrelax_v4(U, K);
        store_to_planes_v4(pl_p_mu, h, U_new);
    }
#endif

    const int h_base = row * Lxh;
    for (; xh < Lxh; xh++) {
        const SU2 K = compute_staple_soa_row_site(lat, parity, row, xh, mu);
        const SU2 U = lat.load_link(parity, mu, h_base + xh);
        lat.store_link(parity, mu, h_base + xh, su2_overrelax(U, K));
    }
}

}  // namespace detail_soa

inline void hybrid_step_soa(LatticeSoA& lat,
                            double beta,
                            int n_hb,
                            int n_or,
                            std::vector<CacheAlignedRNG<Xoshiro256PlusPlus>>& thread_rngs) noexcept {
    #pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        Xoshiro256PlusPlus local_rng = thread_rngs[static_cast<std::size_t>(tid)].engine;

        for (int hb = 0; hb < n_hb; hb++) {
            for (int mu = 0; mu < ND; mu++) {
#if defined(__AVX2__)
                int nu_list[3];
                { int k = 0; for (int nu = 0; nu < ND; nu++) if (nu != mu) nu_list[k++] = nu; }
#endif
                for (int parity = 0; parity < 2; parity++) {
#if defined(__AVX2__)
                    const int q = 1 - parity;
                    const auto pl_p_mu = detail_soa::get_planes(lat, parity, mu);
                    const auto pl_q_mu = detail_soa::get_const_planes(lat, q, mu);
                    const detail_soa::ConstPlanePtrs4 pl_p_nu[3] = {
                        detail_soa::get_const_planes(lat, parity, nu_list[0]),
                        detail_soa::get_const_planes(lat, parity, nu_list[1]),
                        detail_soa::get_const_planes(lat, parity, nu_list[2])
                    };
                    const detail_soa::ConstPlanePtrs4 pl_q_nu[3] = {
                        detail_soa::get_const_planes(lat, q, nu_list[0]),
                        detail_soa::get_const_planes(lat, q, nu_list[1]),
                        detail_soa::get_const_planes(lat, q, nu_list[2])
                    };
#endif
                    #pragma omp for schedule(static)
                    for (int row = 0; row < lat.n_rows; row++) {
                        detail_soa::update_parity_mu_heatbath_row(
                            lat, parity, mu, row, beta, local_rng
#if defined(__AVX2__)
                            , nu_list, pl_p_mu, pl_q_mu, pl_p_nu, pl_q_nu
#endif
                        );
                    }
                }
            }
        }

        for (int or_sw = 0; or_sw < n_or; or_sw++) {
            for (int mu = 0; mu < ND; mu++) {
#if defined(__AVX2__)
                int nu_list[3];
                { int k = 0; for (int nu = 0; nu < ND; nu++) if (nu != mu) nu_list[k++] = nu; }
#endif
                for (int parity = 0; parity < 2; parity++) {
#if defined(__AVX2__)
                    const int q = 1 - parity;
                    const auto pl_p_mu = detail_soa::get_planes(lat, parity, mu);
                    const auto pl_cp_mu = detail_soa::get_const_planes(lat, parity, mu);
                    const auto pl_q_mu = detail_soa::get_const_planes(lat, q, mu);
                    const detail_soa::ConstPlanePtrs4 pl_p_nu[3] = {
                        detail_soa::get_const_planes(lat, parity, nu_list[0]),
                        detail_soa::get_const_planes(lat, parity, nu_list[1]),
                        detail_soa::get_const_planes(lat, parity, nu_list[2])
                    };
                    const detail_soa::ConstPlanePtrs4 pl_q_nu[3] = {
                        detail_soa::get_const_planes(lat, q, nu_list[0]),
                        detail_soa::get_const_planes(lat, q, nu_list[1]),
                        detail_soa::get_const_planes(lat, q, nu_list[2])
                    };
#endif
                    #pragma omp for schedule(static)
                    for (int row = 0; row < lat.n_rows; row++) {
                        detail_soa::update_parity_mu_overrelax_row(
                            lat, parity, mu, row
#if defined(__AVX2__)
                            , nu_list, pl_p_mu, pl_cp_mu, pl_q_mu, pl_p_nu, pl_q_nu
#endif
                        );
                    }
                }
            }
        }

        thread_rngs[static_cast<std::size_t>(tid)].engine = local_rng;
    }
}

inline void overrelax_sweep_soa(LatticeSoA& lat) noexcept {
    #pragma omp parallel
    {
        for (int mu = 0; mu < ND; mu++) {
#if defined(__AVX2__)
            int nu_list[3];
            { int k = 0; for (int nu = 0; nu < ND; nu++) if (nu != mu) nu_list[k++] = nu; }
#endif
            for (int parity = 0; parity < 2; parity++) {
#if defined(__AVX2__)
                const int q = 1 - parity;
                const auto pl_p_mu = detail_soa::get_planes(lat, parity, mu);
                const auto pl_cp_mu = detail_soa::get_const_planes(lat, parity, mu);
                const auto pl_q_mu = detail_soa::get_const_planes(lat, q, mu);
                const detail_soa::ConstPlanePtrs4 pl_p_nu[3] = {
                    detail_soa::get_const_planes(lat, parity, nu_list[0]),
                    detail_soa::get_const_planes(lat, parity, nu_list[1]),
                    detail_soa::get_const_planes(lat, parity, nu_list[2])
                };
                const detail_soa::ConstPlanePtrs4 pl_q_nu[3] = {
                    detail_soa::get_const_planes(lat, q, nu_list[0]),
                    detail_soa::get_const_planes(lat, q, nu_list[1]),
                    detail_soa::get_const_planes(lat, q, nu_list[2])
                };
#endif
                #pragma omp for schedule(static)
                for (int row = 0; row < lat.n_rows; row++) {
                    detail_soa::update_parity_mu_overrelax_row(
                        lat, parity, mu, row
#if defined(__AVX2__)
                        , nu_list, pl_p_mu, pl_cp_mu, pl_q_mu, pl_p_nu, pl_q_nu
#endif
                    );
                }
            }
        }
    }
}

}  // namespace su2
