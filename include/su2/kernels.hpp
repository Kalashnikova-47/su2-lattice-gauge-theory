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

// Exact SU(2) heatbath update (Creutz rejection sampler; upgraded to
// Kennedy-Pendleton + Overrelaxation in the HPC kernel stage).
template <typename RNG>
inline SU2 su2_heatbath(const SU2& K, double beta, RNG& rng) {
    constexpr double TWO_PI = 6.283185307179586476925286766559;

    double a = std::sqrt(norm2(K));
    if (a < 1e-14) return random_su2(rng);

    SU2 V(K.q[0] / a, K.q[1] / a, K.q[2] / a, K.q[3] / a);
    double k = beta * a;

    if (k < 1e-8) return mul(random_su2(rng), dag(V));

    std::uniform_real_distribution<double> uni(0.0, 1.0);
    double exp_m2k = std::exp(-2.0 * k);
    double w0;

    for (;;) {
        double arg = exp_m2k + (1.0 - exp_m2k) * uni(rng);
        w0 = 1.0 + std::log(std::max(1e-300, arg)) / k;
        double r2 = uni(rng);
        if (r2 * r2 <= std::max(0.0, 1.0 - w0 * w0)) break;
    }

    double r = std::sqrt(std::max(0.0, 1.0 - w0 * w0));
    double phi = TWO_PI * uni(rng);
    double cth = 2.0 * uni(rng) - 1.0;
    double sth = std::sqrt(std::max(0.0, 1.0 - cth * cth));

    SU2 W(w0, r * sth * std::cos(phi), r * sth * std::sin(phi), r * cth);
    SU2 U = mul(W, dag(V));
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
