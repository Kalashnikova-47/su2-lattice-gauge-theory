#pragma once

#include <array>
#include <cassert>
#include <vector>
#include "su2.hpp"

namespace su2 {

inline constexpr int ND = 4;

// Flat 4D periodic lattice: sites indexed as s = x + Lx*(y + Ly*(z + Lz*t)).
// Neighbour tables are precomputed so inner loops avoid modulo arithmetic.
// even_sites / odd_sites partition sites by coordinate parity for race-free checkerboard sweeps.
struct Lattice {
    int L[ND];
    int vol;
    std::vector<std::array<int, ND>> fwd, bwd;
    std::vector<SU2> links;
    std::vector<int> even_sites, odd_sites;

    Lattice(int Lx, int Ly, int Lz, int Lt) {
        assert(Lx > 0 && Ly > 0 && Lz > 0 && Lt > 0);
        L[0] = Lx;
        L[1] = Ly;
        L[2] = Lz;
        L[3] = Lt;
        vol = Lx * Ly * Lz * Lt;
        links.resize(static_cast<std::size_t>(vol) * ND);
        even_sites.reserve(static_cast<std::size_t>(vol / 2 + 1));
        odd_sites.reserve(static_cast<std::size_t>(vol / 2 + 1));
        build_tables();
    }

    inline int site_idx(int x, int y, int z, int t) const {
        return x + L[0] * (y + L[1] * (z + L[2] * t));
    }

    void build_tables() {
        fwd.resize(static_cast<std::size_t>(vol));
        bwd.resize(static_cast<std::size_t>(vol));
        for (int s = 0; s < vol; s++) {
            int c[ND];
            int v = s;
            c[0] = v % L[0];
            v /= L[0];
            c[1] = v % L[1];
            v /= L[1];
            c[2] = v % L[2];
            c[3] = v / L[2];

            if ((c[0] + c[1] + c[2] + c[3]) % 2 == 0) {
                even_sites.push_back(s);
            } else {
                odd_sites.push_back(s);
            }

            for (int mu = 0; mu < ND; mu++) {
                int cf[ND], cb[ND];
                for (int i = 0; i < ND; i++) {
                    cf[i] = cb[i] = c[i];
                }
                cf[mu] = (c[mu] + 1) % L[mu];
                cb[mu] = (c[mu] - 1 + L[mu]) % L[mu];
                fwd[s][mu] = site_idx(cf[0], cf[1], cf[2], cf[3]);
                bwd[s][mu] = site_idx(cb[0], cb[1], cb[2], cb[3]);
            }
        }
    }

    inline SU2& U(int s, int mu) {
        return links[static_cast<std::size_t>(s) * ND + mu];
    }

    inline const SU2& U(int s, int mu) const {
        return links[static_cast<std::size_t>(s) * ND + mu];
    }

    void cold_start() {
        for (auto& u : links) {
            u = SU2();
        }
    }

    template <typename RNG>
    void hot_start(RNG& rng) {
        for (auto& u : links) {
            u = random_su2(rng);
        }
    }
};

}  // namespace su2
