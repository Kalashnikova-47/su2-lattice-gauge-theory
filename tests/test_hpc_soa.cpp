#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <omp.h>
#include <vector>

#include "su2/kernels.hpp"
#include "su2/kernels_soa.hpp"
#include "su2/lattice.hpp"
#include "su2/lattice_soa.hpp"
#include "su2/observables.hpp"
#include "su2/observables_soa.hpp"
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

void test_soa_roundtrip_and_alignment() {
    su2::Lattice aos(6, 4, 8, 4);
    su2::Xoshiro256PlusPlus rng(20261220ULL);
    aos.hot_start(rng);

    su2::LatticeSoA soa = su2::LatticeSoA::from_aos(aos);

    for (int p = 0; p < 2; p++) {
        for (int mu = 0; mu < su2::ND; mu++) {
            for (int c = 0; c < 4; c++) {
                const auto addr = reinterpret_cast<std::uintptr_t>(soa.plane(p, mu, c));
                REQUIRE((addr % 64ULL) == 0ULL);
            }
        }
    }

    su2::Lattice back = soa.to_aos();
    REQUIRE(back.links.size() == aos.links.size());
    for (std::size_t i = 0; i < aos.links.size(); i++) {
        for (int c = 0; c < 4; c++) {
            REQUIRE(back.links[i].q[c] == aos.links[i].q[c]);
        }
    }

    std::cout << "[PASS] LatticeSoA 64B plane alignment & bit-exact AoS <-> SoA round-trip\n";
}

void test_soa_table_free_stencil_vs_aos() {
    su2::Lattice aos(6, 8, 10, 4);
    su2::Xoshiro256PlusPlus rng(987654321ULL);
    aos.hot_start(rng);
    su2::LatticeSoA soa = su2::LatticeSoA::from_aos(aos);

    for (int t = 0; t < aos.L[3]; t++) {
        for (int z = 0; z < aos.L[2]; z++) {
            for (int y = 0; y < aos.L[1]; y++) {
                for (int x = 0; x < aos.L[0]; x++) {
                    const int s = aos.site_idx(x, y, z, t);
                    const int parity = (x + y + z + t) & 1;
                    const int xh = x >> 1;

                    for (int mu = 0; mu < su2::ND; mu++) {
                        const su2::SU2 K_aos = su2::compute_staple(aos, s, mu);
                        const su2::SU2 K_soa =
                            su2::compute_staple_soa_site(soa, parity, y, z, t, xh, mu);

                        for (int c = 0; c < 4; c++) {
                            REQUIRE(std::abs(K_aos.q[c] - K_soa.q[c]) < 1e-14);
                        }
                    }
                }
            }
        }
    }

    std::cout << "[PASS] Table-free SoA 4D staple stencil matches AoS across all sites & directions (< 1e-14)\n";
}

void test_avx2_observables_and_overrelax_equivalence() {
    omp_set_num_threads(4);
    su2::Xoshiro256PlusPlus rng(0x55AA1234ULL);

    // Exercise Lx = 6 (scalar tail only), 8 (1 AVX2 vector with wrap),
    // 12 (1 AVX2 vector + 2 scalar tail), and 16 (2 full AVX2 vectors).
    for (int Lx : {6, 8, 12, 16}) {
        su2::Lattice aos(Lx, 6, 6, 4);
        aos.hot_start(rng);
        su2::LatticeSoA soa = su2::LatticeSoA::from_aos(aos);

        const double p_aos = su2::measure_plaquette(aos);
        const double p_soa = su2::measure_plaquette_soa(soa);
        const double l_aos = su2::measure_polyakov(aos);
        const double l_soa = su2::measure_polyakov_soa(soa);

        REQUIRE(std::abs(p_aos - p_soa) < 1e-13);
        REQUIRE(std::abs(l_aos - l_soa) < 1e-13);

        // 1. After 1 full 8-substep Gauss-Seidel OR sweep, every link in AVX2/SoA
        //    must match scalar AoS to within IEEE-754 FMA associativity (< 1e-12).
        su2::overrelax_sweep_parallel(aos);
        su2::overrelax_sweep_soa(soa);

        su2::Lattice soa_after_1 = soa.to_aos();
        for (std::size_t idx = 0; idx < aos.links.size(); idx++) {
            for (int c = 0; c < 4; c++) {
                REQUIRE(std::abs(aos.links[idx].q[c] - soa_after_1.links[idx].q[c]) < 1e-12);
            }
        }

        // 2. Across 20 chaotic microcanonical OR sweeps, AVX2/SoA must conserve
        //    the global Wilson plaquette action (< 1e-12) and link unitarity (< 1e-13).
        for (int sw = 0; sw < 20; sw++) {
            su2::overrelax_sweep_soa(soa);
        }
        REQUIRE(std::abs(su2::measure_plaquette_soa(soa) - p_soa) < 1e-12);

        su2::Lattice soa_after_21 = soa.to_aos();
        for (const auto& u : soa_after_21.links) {
            REQUIRE(std::abs(su2::norm2(u) - 1.0) < 1e-13);
        }
    }

    std::cout << "[PASS] AVX2/SoA plaquette, Polyakov, 1-sweep link equivalence & 21-sweep OR energy conservation\n";
}

void test_soa_hybrid_equilibrium_limits() {
    omp_set_num_threads(4);
    std::vector<su2::CacheAlignedRNG<su2::Xoshiro256PlusPlus>> rngs(4);
    for (int i = 0; i < 4; i++) {
        rngs[static_cast<std::size_t>(i)].seed(su2::splitmix64_seed(424242ULL, i));
    }

    // Strong coupling: beta = 0.2 -> <P> = 0.05
    {
        su2::LatticeSoA lat(8, 4, 4, 4);
        lat.hot_start_parallel(rngs);
        for (int sw = 0; sw < 30; sw++) su2::hybrid_step_soa(lat, 0.2, 1, 2, rngs);
        double sum = 0.0;
        const int n_meas = 120;
        for (int m = 0; m < n_meas; m++) {
            su2::hybrid_step_soa(lat, 0.2, 1, 2, rngs);
            sum += su2::measure_plaquette_soa(lat);
        }
        REQUIRE(std::abs(sum / n_meas - 0.05) < 0.005);
    }

    // Weak coupling: beta = 16.0 -> <P> = 1 - 3/(4*beta) = 0.953125
    {
        su2::LatticeSoA lat(8, 4, 4, 4);
        for (int sw = 0; sw < 50; sw++) su2::hybrid_step_soa(lat, 16.0, 1, 4, rngs);
        double sum = 0.0;
        const int n_meas = 100;
        for (int m = 0; m < n_meas; m++) {
            su2::hybrid_step_soa(lat, 16.0, 1, 4, rngs);
            sum += su2::measure_plaquette_soa(lat);
        }
        REQUIRE(std::abs(sum / n_meas - 0.953125) < 0.004);
    }

    std::cout << "[PASS] Single-region OpenMP + AVX2/SoA hybrid equilibrium limits\n";
}

}  // namespace

int main() {
    test_soa_roundtrip_and_alignment();
    test_soa_table_free_stencil_vs_aos();
    test_avx2_observables_and_overrelax_equivalence();
    test_soa_hybrid_equilibrium_limits();
    return 0;
}
