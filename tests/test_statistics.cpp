#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#include "su2/statistics.hpp"

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "Test failed at " << __FILE__ << ":" << __LINE__           \
                      << " : " << #cond << "\n";                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

void test_jackknife_exact() {
    // 4 bins of size 2 with bin means {1, 2, 3, 4} -> sample mean 2.5,
    // sample variance s^2 = 5/3, stderr = sqrt(s^2 / 4) = sqrt(5/12).
    std::vector<double> data = {1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0};
    su2::Res r = su2::jackknife(data, 2);
    REQUIRE(std::abs(r.mean - 2.5) < 1e-14);
    REQUIRE(std::abs(r.err - std::sqrt(5.0 / 12.0)) < 1e-14);

    // Guard against Nb <= 1 or invalid bin size
    su2::Res bad1 = su2::jackknife(data, 8);
    REQUIRE(bad1.mean == 0.0 && bad1.err == 0.0);
    su2::Res bad2 = su2::jackknife(data, 0);
    REQUIRE(bad2.mean == 0.0 && bad2.err == 0.0);

    std::cout << "[PASS] Binned jackknife exact values & guards\n";
}

void test_jackknife_derived() {
    // Perfect Z(2) symmetric broken phase: Lb alternates +0.5 and -0.5.
    // |L| = 0.5, L^2 = 0.25, L^4 = 0.0625 -> chi = 0, U4 = 1 - 1/3 = 2/3.
    std::vector<double> z2 = {0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5};
    su2::Res L_abs, chi, U4;
    su2::jackknife_derived(z2, 2, 512.0, L_abs, chi, U4);
    REQUIRE(std::abs(L_abs.mean - 0.5) < 1e-14);
    REQUIRE(std::abs(chi.mean) < 1e-14);
    REQUIRE(std::abs(U4.mean - 2.0 / 3.0) < 1e-14);
    REQUIRE(std::abs(L_abs.err) < 1e-14);
    REQUIRE(std::abs(chi.err) < 1e-14);
    REQUIRE(std::abs(U4.err) < 1e-14);

    // Guard when Nb <= 1
    su2::jackknife_derived(z2, 8, 512.0, L_abs, chi, U4);
    REQUIRE(L_abs.mean == 0.0 && chi.mean == 0.0 && U4.mean == 0.0);

    std::cout << "[PASS] Joint derived jackknife observables & guards\n";
}

void test_integrated_autocorr_time() {
    std::mt19937_64 rng(1234567ULL);
    std::normal_distribution<double> norm(0.0, 1.0);

    // 1. i.i.d. white noise: exact tau_int = 0.5, N_eff = N
    {
        const std::size_t N = 20000;
        std::vector<double> white(N);
        for (std::size_t i = 0; i < N; i++) white[i] = norm(rng);
        const double tau = su2::integrated_autocorr_time(white);
        REQUIRE(std::abs(tau - 0.5) < 0.08);
        const double n_eff = su2::effective_sample_size(N, tau);
        REQUIRE(std::abs(n_eff - static_cast<double>(N)) < 0.16 * static_cast<double>(N));
    }

    // 2. AR(1) Markov chain x_{t+1} = rho * x_t + eps_t:
    //    exact tau_int = 0.5 * (1 + rho) / (1 - rho).
    for (double rho : {0.80, 0.90}) {
        const std::size_t N = 50000;
        std::vector<double> ar1(N);
        double x = 0.0;
        for (int burn = 0; burn < 500; burn++) x = rho * x + norm(rng);
        for (std::size_t i = 0; i < N; i++) {
            x = rho * x + norm(rng);
            ar1[i] = x;
        }
        const double exact_tau = 0.5 * (1.0 + rho) / (1.0 - rho);
        const double est_tau = su2::integrated_autocorr_time(ar1);
        REQUIRE(std::abs(est_tau - exact_tau) < 0.15 * exact_tau);
    }

    std::cout << "[PASS] Madras-Sokal integrated autocorrelation time on white noise & AR(1)\n";
}

}  // namespace

int main() {
    test_jackknife_exact();
    test_jackknife_derived();
    test_integrated_autocorr_time();
    return 0;
}
