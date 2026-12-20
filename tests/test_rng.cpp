#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <vector>

#include "su2/kernels.hpp"
#include "su2/lattice.hpp"
#include "su2/observables.hpp"
#include "su2/rng.hpp"

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "Test failed at " << __FILE__ << ":" << __LINE__           \
                      << " : " << #cond << "\n";                                    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

void test_xoshiro_properties_and_alignment() {
    static_assert(sizeof(su2::Xoshiro256PlusPlus) == 32,
                  "Xoshiro256PlusPlus state must be 32 bytes");
    static_assert(alignof(su2::CacheAlignedRNG<>) == 64,
                  "CacheAlignedRNG must be 64-byte aligned");
    static_assert(sizeof(su2::CacheAlignedRNG<>) == 64,
                  "CacheAlignedRNG must occupy one 64-byte cache line");

    su2::Xoshiro256PlusPlus rng(0x123456789ABCDEF0ULL);
    const int n = 200000;
    double sum = 0.0, sum_sq = 0.0, lag1 = 0.0;
    double prev = rng.uniform01();

    for (int i = 0; i < n; i++) {
        const double u = rng.uniform01();
        const double u_open = rng.uniform_open01();
        REQUIRE(u >= 0.0 && u < 1.0);
        REQUIRE(u_open > 0.0 && u_open < 1.0);
        sum += u;
        sum_sq += u * u;
        lag1 += (prev - 0.5) * (u - 0.5);
        prev = u;
    }

    const double mean = sum / n;
    const double var = sum_sq / n - mean * mean;
    REQUIRE(std::abs(mean - 0.5) < 0.004);
    REQUIRE(std::abs(var - 1.0 / 12.0) < 0.002);
    REQUIRE(std::abs(lag1 / n) < 0.002);

    // Verify jump() advances stream cleanly without colliding
    su2::Xoshiro256PlusPlus r1(77ULL), r2(77ULL);
    r2.jump();
    REQUIRE(r1() != r2());

    std::cout << "[PASS] Xoshiro256PlusPlus moments, open/closed intervals & 64B cache alignment\n";
}

void test_philox_known_vector_and_thread_invariance() {
    // Random123 Philox4x32-10 zero-key/zero-counter reference bijection check (non-trivial output)
    const auto out0 = su2::Philox4x32_10::bijection({0U, 0U, 0U, 0U}, {0U, 0U});
    // Reference Philox4x32-10(ctr=0, key=0) from Salmon et al. Random123 test suite:
    // {0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}
    REQUIRE(out0[0] == 0x6627e8d5U);
    REQUIRE(out0[1] == 0xe169c58dU);
    REQUIRE(out0[2] == 0xbc57ac4cU);
    REQUIRE(out0[3] == 0x9b00dbd8U);

    // Prove thread-count-invariant heatbath evolution using counter-based PhiloxSiteStream!
    auto run_philox_sweeps = [](int num_threads) {
        omp_set_num_threads(num_threads);
        su2::Lattice lat(4, 4, 4, 4);
        lat.cold_start();
        const std::uint64_t seed = 0xA5A5F0F011223344ULL;
        const double beta = 2.30;

        for (int sw = 0; sw < 15; sw++) {
            for (int mu = 0; mu < su2::ND; mu++) {
                const std::uint32_t tag = static_cast<std::uint32_t>(sw * su2::ND + mu);

                #pragma omp parallel for
                for (std::size_t i = 0; i < lat.even_sites.size(); i++) {
                    int s = lat.even_sites[i];
                    su2::PhiloxSiteStream site_rng(seed, tag, static_cast<std::uint32_t>(s));
                    lat.U(s, mu) = su2::su2_heatbath(su2::compute_staple(lat, s, mu), beta, site_rng);
                }

                #pragma omp parallel for
                for (std::size_t i = 0; i < lat.odd_sites.size(); i++) {
                    int s = lat.odd_sites[i];
                    su2::PhiloxSiteStream site_rng(seed, tag, static_cast<std::uint32_t>(s));
                    lat.U(s, mu) = su2::su2_heatbath(su2::compute_staple(lat, s, mu), beta, site_rng);
                }
            }
        }
        return lat.links;
    };

    const auto links_1t = run_philox_sweeps(1);
    const auto links_4t = run_philox_sweeps(4);
    REQUIRE(links_1t.size() == links_4t.size());
    for (std::size_t idx = 0; idx < links_1t.size(); idx++) {
        for (int c = 0; c < 4; c++) {
            REQUIRE(links_1t[idx].q[c] == links_4t[idx].q[c]);
        }
    }

    std::cout << "[PASS] Philox4x32-10 Random123 KAT vector & bit-exact thread-count invariance\n";
}

}  // namespace

int main() {
    test_xoshiro_properties_and_alignment();
    test_philox_known_vector_and_thread_invariance();
    return 0;
}
