#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>

#include "su2/kernels.hpp"
#include "su2/lattice.hpp"
#include "su2/lattice_soa.hpp"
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

void test_soa_roundtrip_and_alignment() {
    su2::Lattice aos(6, 4, 8, 4);  // Asymmetric 4D torus to catch any axis-transposition bugs
    su2::Xoshiro256PlusPlus rng(20261220ULL);
    aos.hot_start(rng);

    su2::LatticeSoA soa = su2::LatticeSoA::from_aos(aos);

    // Check 64-byte alignment of every (parity, mu, comp) plane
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
    // Asymmetric 6 x 8 x 10 x 4 lattice exercises every x-parity bit and wrap boundary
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

}  // namespace

int main() {
    test_soa_roundtrip_and_alignment();
    test_soa_table_free_stencil_vs_aos();
    return 0;
}
