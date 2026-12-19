#pragma once

#include <algorithm>
#include <cmath>
#include <omp.h>
#include <random>
#include <vector>
#include "lattice.hpp"
#include "su2.hpp"

namespace su2 {

// Collects the 2*(ND-1) = 6 3-link staples attached to U_mu(s).
// Local link action: S_link = -(beta/2) ReTr[U_mu(s) * K].
inline SU2 compute_staple(const Lattice& lat, int s, int mu) {
    SU2 K(0.0, 0.0, 0.0, 0.0);
    int s_pmu = lat.fwd[s][mu];
    for (int nu = 0; nu < ND; nu++) {
        if (nu == mu) continue;
        int s_pnu = lat.fwd[s][nu];
        int s_mnu = lat.bwd[s][nu];
        // Forward staple: U_nu(s+mu) * U_mu^dag(s+nu) * U_nu^dag(s)
        SU2 F = mul(lat.U(s_pmu, nu), mul(dag(lat.U(s_pnu, mu)), dag(lat.U(s, nu))));
        // Backward staple: U_nu^dag(s+mu-nu) * U_mu^dag(s-nu) * U_nu(s-nu)
        SU2 B = mul(dag(lat.U(lat.fwd[s_mnu][mu], nu)), mul(dag(lat.U(s_mnu, mu)), lat.U(s_mnu, nu)));
        K = add(K, add(F, B));
    }
    return K;
}

namespace detail {

// Marsaglia (1972) trig-free uniform sampling on the 2-sphere S^2 of given radius.
template <typename RNG>
inline void sample_sphere_s2(double radius,
                             RNG& rng,
                             std::uniform_real_distribution<double>& uni,
                             double& w1,
                             double& w2,
                             double& w3) {
    double u1, u2, s;
    do {
        u1 = 2.0 * uni(rng) - 1.0;
        u2 = 2.0 * uni(rng) - 1.0;
        s = u1 * u1 + u2 * u2;
    } while (s >= 1.0);

    const double factor = 2.0 * radius * std::sqrt(1.0 - s);
    w1 = u1 * factor;
    w2 = u2 * factor;
    w3 = radius * (1.0 - 2.0 * s);
}

// Creutz (1980) sampler for strong-coupling / small-k links (k <= 1.5),
// where acceptance is 65%--78.5% and exp(-2k) >= 0.0498 never underflows.
template <typename RNG>
inline double sample_w0_creutz(double k,
                               RNG& rng,
                               std::uniform_real_distribution<double>& uni) {
    const double exp_m2k = std::exp(-2.0 * k);
    for (;;) {
        const double u1 = 1.0 - uni(rng);  // strictly in (0, 1]
        const double w0 = 1.0 + std::log(exp_m2k + (1.0 - exp_m2k) * u1) / k;
        const double r2 = uni(rng);
        if (r2 * r2 <= std::max(0.0, 1.0 - w0 * w0)) {
            return w0;
        }
    }
}

// Kennedy-Pendleton (1985) exact sampler for k > 1.5 using w0 = 1 - 2*lambda^2
// and trig-free Marsaglia polar Gamma(3/2, 1) proposal. Acceptance increases
// monotonically from ~68% at k = 1.5 to >93% near beta_c and -> 100% as k -> inf.
template <typename RNG>
inline double sample_w0_kennedy_pendleton(double k,
                                          RNG& rng,
                                          std::uniform_real_distribution<double>& uni) {
    for (;;) {
        double v1, v2, s;
        do {
            v1 = 2.0 * uni(rng) - 1.0;
            v2 = 2.0 * uni(rng) - 1.0;
            s = v1 * v1 + v2 * v2;
        } while (s >= 1.0 || s == 0.0);

        const double u1 = 1.0 - uni(rng);  // strictly in (0, 1]
        const double lambda_sq = -(std::log(u1) + (v1 * v1 / s) * std::log(s)) / (2.0 * k);
        const double u4 = uni(rng);
        if (u4 * u4 + lambda_sq <= 1.0) {
            return 1.0 - 2.0 * lambda_sq;
        }
    }
}

}  // namespace detail

// Hybrid Creutz / Kennedy-Pendleton exact SU(2) heatbath update with
// trig-free Marsaglia S^2 vector reconstruction.
// Samples U from dP(U) proportional to dU * exp((beta/2) ReTr[U * K]).
template <typename RNG>
inline SU2 su2_heatbath(const SU2& K, double beta, RNG& rng) {
    constexpr double KP_CROSSOVER_K = 1.5;

    const double a = std::sqrt(norm2(K));
    if (a < 1e-14) return random_su2(rng);

    const double inv_a = 1.0 / a;
    const SU2 V(K.q[0] * inv_a, K.q[1] * inv_a, K.q[2] * inv_a, K.q[3] * inv_a);
    const double k = beta * a;

    if (k < 1e-8) return mul(random_su2(rng), dag(V));

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double w0 = (k > KP_CROSSOVER_K)
                          ? detail::sample_w0_kennedy_pendleton(k, rng, uni)
                          : detail::sample_w0_creutz(k, rng, uni);

    const double r = std::sqrt(std::max(0.0, 1.0 - w0 * w0));
    double w1, w2, w3;
    detail::sample_sphere_s2(r, rng, uni, w1, w2, w3);

    SU2 U = mul(SU2(w0, w1, w2, w3), dag(V));
    reunitarize(U);
    return U;
}

template <typename RNG>
inline void heatbath_sweep_parallel(Lattice& lat, double beta, std::vector<RNG>& thread_rngs) {
    for (int mu = 0; mu < ND; mu++) {
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& rng = thread_rngs[static_cast<std::size_t>(tid)];

            #pragma omp for
            for (std::size_t i = 0; i < lat.even_sites.size(); i++) {
                int s = lat.even_sites[i];
                lat.U(s, mu) = su2_heatbath(compute_staple(lat, s, mu), beta, rng);
            }
        }

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& rng = thread_rngs[static_cast<std::size_t>(tid)];

            #pragma omp for
            for (std::size_t i = 0; i < lat.odd_sites.size(); i++) {
                int s = lat.odd_sites[i];
                lat.U(s, mu) = su2_heatbath(compute_staple(lat, s, mu), beta, rng);
            }
        }
    }
}

}  // namespace su2
