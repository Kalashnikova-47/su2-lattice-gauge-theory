#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "su2/kernels.hpp"
#include "su2/lattice.hpp"
#include "su2/observables.hpp"
#include "su2/su2.hpp"

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "Test failed at " << __FILE__ << ":" << __LINE__           \
                      << " : " << #cond << "\n";                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

void test_su2_algebra() {
    std::mt19937_64 rng(42ULL);
    for (int i = 0; i < 1000; i++) {
        su2::SU2 A = su2::random_su2(rng);
        su2::SU2 B = su2::random_su2(rng);
        REQUIRE(std::abs(su2::norm2(A) - 1.0) < 1e-14);

        su2::SU2 id = su2::mul(A, su2::dag(A));
        REQUIRE(std::abs(id.q[0] - 1.0) < 1e-14);
        REQUIRE(std::abs(id.q[1]) < 1e-14);
        REQUIRE(std::abs(id.q[2]) < 1e-14);
        REQUIRE(std::abs(id.q[3]) < 1e-14);

        su2::SU2 C = su2::mul(A, B);
        REQUIRE(std::abs(su2::norm2(C) - 1.0) < 1e-13);
    }
    std::cout << "[PASS] SU(2) quaternion algebra & unitarity\n";
}

void test_gauge_invariance() {
    std::mt19937_64 rng(2026ULL);
    su2::Lattice lat(4, 4, 4, 4);
    lat.hot_start(rng);

    const double plaq_before = su2::measure_plaquette(lat);
    const double poly_before = su2::measure_polyakov(lat);

    std::vector<su2::SU2> g(static_cast<std::size_t>(lat.vol));
    for (int s = 0; s < lat.vol; s++) {
        g[static_cast<std::size_t>(s)] = su2::random_su2(rng);
    }

    // Apply U'_mu(s) = g(s) * U_mu(s) * g^dag(s + mu)
    for (int s = 0; s < lat.vol; s++) {
        for (int mu = 0; mu < su2::ND; mu++) {
            int s_pmu = lat.fwd[s][mu];
            lat.U(s, mu) = su2::mul(g[static_cast<std::size_t>(s)],
                                    su2::mul(lat.U(s, mu),
                                             su2::dag(g[static_cast<std::size_t>(s_pmu)])));
        }
    }

    const double plaq_after = su2::measure_plaquette(lat);
    const double poly_after = su2::measure_polyakov(lat);

    REQUIRE(std::abs(plaq_before - plaq_after) < 1e-13);
    REQUIRE(std::abs(poly_before - poly_after) < 1e-13);

    // Verify OpenMP parallel observable reductions agree across thread counts
    omp_set_num_threads(1);
    const double plaq_1t = su2::measure_plaquette(lat);
    const double poly_1t = su2::measure_polyakov(lat);
    omp_set_num_threads(4);
    const double plaq_4t = su2::measure_plaquette(lat);
    const double poly_4t = su2::measure_polyakov(lat);
    REQUIRE(std::abs(plaq_1t - plaq_4t) < 1e-14);
    REQUIRE(std::abs(poly_1t - poly_4t) < 1e-14);

    std::cout << "[PASS] Local SU(2) gauge invariance & parallel observable reduction (delta < 1e-13)\n";
}

void test_unitarity_and_reproducibility() {
    const std::uint64_t seed = 0xCAFEBABE12345678ULL;
    REQUIRE(su2::splitmix64_seed(seed, 0) != su2::splitmix64_seed(seed, 1));
    REQUIRE((su2::splitmix64_seed(seed, 0) >> 32) != 0);

    auto run_short = [seed]() {
        su2::Lattice lat(4, 4, 4, 4);
        std::vector<std::mt19937_64> rngs(2);
        rngs[0].seed(su2::splitmix64_seed(seed, 0));
        rngs[1].seed(su2::splitmix64_seed(seed, 1));
        lat.hot_start(rngs[0]);
        for (int sw = 0; sw < 100; sw++) {
            su2::heatbath_sweep_parallel(lat, 2.30, rngs);
        }
        for (const auto& u : lat.links) {
            REQUIRE(std::abs(su2::norm2(u) - 1.0) < 1e-13);
        }
        return su2::measure_plaquette(lat);
    };

    omp_set_num_threads(2);
    const double p1 = run_short();
    const double p2 = run_short();
    REQUIRE(p1 == p2);
    std::cout << "[PASS] Unitarity preservation & 64-bit deterministic reproducibility\n";
}

void test_strong_and_weak_coupling_limits() {
    omp_set_num_threads(2);
    std::vector<std::mt19937_64> rngs(2);
    rngs[0].seed(su2::splitmix64_seed(777ULL, 0));
    rngs[1].seed(su2::splitmix64_seed(777ULL, 1));

    // Strong coupling: beta = 0.2 -> <P> = beta/4 + O(beta^3) = 0.05
    {
        su2::Lattice lat(4, 4, 4, 4);
        lat.hot_start(rngs[0]);
        for (int sw = 0; sw < 50; sw++) su2::heatbath_sweep_parallel(lat, 0.2, rngs);
        double sum = 0.0;
        const int n_meas = 200;
        for (int m = 0; m < n_meas; m++) {
            su2::heatbath_sweep_parallel(lat, 0.2, rngs);
            sum += su2::measure_plaquette(lat);
        }
        double avg = sum / n_meas;
        REQUIRE(std::abs(avg - 0.05) < 0.005);
    }

    // Weak coupling: beta = 16.0 -> <P> = 1 - 3/(4*beta) + O(beta^-2) = 0.953125
    {
        su2::Lattice lat(4, 4, 4, 4);
        lat.cold_start();
        for (int sw = 0; sw < 100; sw++) su2::heatbath_sweep_parallel(lat, 16.0, rngs);
        double sum = 0.0;
        const int n_meas = 200;
        for (int m = 0; m < n_meas; m++) {
            su2::heatbath_sweep_parallel(lat, 16.0, rngs);
            sum += su2::measure_plaquette(lat);
        }
        double avg = sum / n_meas;
        REQUIRE(std::abs(avg - 0.953125) < 0.004);
    }

    std::cout << "[PASS] Strong-coupling & weak-coupling asymptotic plaquette limits\n";
}

// Exact ratio I_2(k) / I_1(k) via convergent power series (accurate to 1e-15 for k <= 20).
double bessel_i2_over_i1(double k) {
    const double half_k = 0.5 * k;
    const double x2 = half_k * half_k;
    double term1 = half_k;               // m=0 for I_1: (k/2)^1 / (0! 1!)
    double term2 = 0.5 * half_k * half_k; // m=0 for I_2: (k/2)^2 / (0! 2!)
    double sum1 = term1;
    double sum2 = term2;
    for (int m = 1; m <= 45; m++) {
        term1 *= x2 / (static_cast<double>(m) * static_cast<double>(m + 1));
        term2 *= x2 / (static_cast<double>(m) * static_cast<double>(m + 2));
        sum1 += term1;
        sum2 += term2;
    }
    return sum2 / sum1;
}

void test_single_link_boltzmann_moments() {
    std::mt19937_64 rng(20261219ULL);
    const int n_samples = 120000;

    // Test Creutz branch (k = 0.8), KP crossover (k = 2.0), and deep KP (k = 12.0)
    for (double k : {0.8, 2.0, 12.0}) {
        const su2::SU2 V = su2::random_su2(rng);
        const double a = 2.5;
        const double beta = k / a;
        const su2::SU2 K(a * V.q[0], a * V.q[1], a * V.q[2], a * V.q[3]);

        double sum_w0 = 0.0, sum_w0_sq = 0.0;
        double sum_w1 = 0.0, sum_w2 = 0.0, sum_w3 = 0.0;
        double sum_w1_sq = 0.0, sum_w2_sq = 0.0, sum_w3_sq = 0.0;

        for (int i = 0; i < n_samples; i++) {
            const su2::SU2 U = su2::su2_heatbath(K, beta, rng);
            // Recover W = U * V, whose distribution must be dW * exp(k * w0)
            const su2::SU2 W = su2::mul(U, V);
            sum_w0 += W.q[0];
            sum_w0_sq += W.q[0] * W.q[0];
            sum_w1 += W.q[1];
            sum_w2 += W.q[2];
            sum_w3 += W.q[3];
            sum_w1_sq += W.q[1] * W.q[1];
            sum_w2_sq += W.q[2] * W.q[2];
            sum_w3_sq += W.q[3] * W.q[3];
        }

        const double exact_w0 = bessel_i2_over_i1(k);
        const double exact_w0_sq = 1.0 - (3.0 / k) * exact_w0;
        const double exact_wi_sq = exact_w0 / k;

        REQUIRE(std::abs(sum_w0 / n_samples - exact_w0) < 0.005);
        REQUIRE(std::abs(sum_w0_sq / n_samples - exact_w0_sq) < 0.005);
        REQUIRE(std::abs(sum_w1 / n_samples) < 0.006);
        REQUIRE(std::abs(sum_w2 / n_samples) < 0.006);
        REQUIRE(std::abs(sum_w3 / n_samples) < 0.006);
        REQUIRE(std::abs(sum_w1_sq / n_samples - exact_wi_sq) < 0.005);
        REQUIRE(std::abs(sum_w2_sq / n_samples - exact_wi_sq) < 0.005);
        REQUIRE(std::abs(sum_w3_sq / n_samples - exact_wi_sq) < 0.005);
    }

    std::cout << "[PASS] Single-link Kennedy-Pendleton & Marsaglia S^2 exact Bessel moments\n";
}

void test_microcanonical_overrelaxation() {
    std::mt19937_64 rng(998877ULL);

    // 1. Single-link identity: Householder reflection == V^dag * U^dag * V^dag,
    //    exact action conservation ReTr(U' K) == ReTr(U K), and involution (U')' == U.
    for (int i = 0; i < 1000; i++) {
        const su2::SU2 U = su2::random_su2(rng);
        const su2::SU2 V = su2::random_su2(rng);
        const double a = 3.7;
        const su2::SU2 K(a * V.q[0], a * V.q[1], a * V.q[2], a * V.q[3]);

        const su2::SU2 U_or = su2::su2_overrelax(U, K);
        const su2::SU2 U_grp = su2::mul(su2::dag(V), su2::mul(su2::dag(U), su2::dag(V)));

        for (int c = 0; c < 4; c++) {
            REQUIRE(std::abs(U_or.q[c] - U_grp.q[c]) < 1e-14);
        }

        const double action_before = su2::mul(U, K).q[0];
        const double action_after = su2::mul(U_or, K).q[0];
        REQUIRE(std::abs(action_before - action_after) < 1e-13);

        const su2::SU2 U_back = su2::su2_overrelax(U_or, K);
        for (int c = 0; c < 4; c++) {
            REQUIRE(std::abs(U_back.q[c] - U.q[c]) < 1e-14);
        }
    }

    // 2. Full 4D lattice checkerboard OR conservation: global plaquette action
    //    must remain invariant to machine precision while links move non-trivially.
    omp_set_num_threads(2);
    su2::Lattice lat(4, 4, 4, 4);
    lat.hot_start(rng);
    const std::vector<su2::SU2> links_init = lat.links;
    const double plaq_init = su2::measure_plaquette(lat);

    for (int sw = 0; sw < 25; sw++) {
        su2::overrelax_sweep_parallel(lat);
    }

    const double plaq_after = su2::measure_plaquette(lat);
    REQUIRE(std::abs(plaq_init - plaq_after) < 1e-13);

    double total_disp = 0.0;
    for (std::size_t idx = 0; idx < lat.links.size(); idx++) {
        REQUIRE(std::abs(su2::norm2(lat.links[idx]) - 1.0) < 1e-13);
        double d2 = 0.0;
        for (int c = 0; c < 4; c++) {
            double dq = lat.links[idx].q[c] - links_init[idx].q[c];
            d2 += dq * dq;
        }
        total_disp += std::sqrt(d2);
    }
    REQUIRE(total_disp / static_cast<double>(lat.links.size()) > 0.5);

    // 3. Hybrid (1 HB + 4 OR) equilibrium verification in weak coupling (beta = 16.0).
    std::vector<std::mt19937_64> rngs(2);
    rngs[0].seed(su2::splitmix64_seed(31415ULL, 0));
    rngs[1].seed(su2::splitmix64_seed(31415ULL, 1));
    lat.cold_start();
    for (int sw = 0; sw < 50; sw++) {
        su2::hybrid_step_parallel(lat, 16.0, 1, 4, rngs);
    }
    double sum_p = 0.0;
    const int n_meas = 100;
    for (int m = 0; m < n_meas; m++) {
        su2::hybrid_step_parallel(lat, 16.0, 1, 4, rngs);
        sum_p += su2::measure_plaquette(lat);
    }
    REQUIRE(std::abs(sum_p / n_meas - 0.953125) < 0.004);

    std::cout << "[PASS] Microcanonical overrelaxation conservation, involution & hybrid equilibrium\n";
}

}  // namespace

int main() {
    test_su2_algebra();
    test_gauge_invariance();
    test_unitarity_and_reproducibility();
    test_strong_and_weak_coupling_limits();
    test_single_link_boltzmann_moments();
    test_microcanonical_overrelaxation();
    return 0;
}
