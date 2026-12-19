#pragma once

#include <omp.h>
#include "lattice.hpp"
#include "su2.hpp"

namespace su2 {

// Average plaquette <P> = (1/N_plaq) sum (1/2) ReTr[U_{mu,nu}].
// For SU(2), (1/2) ReTr[U] = q[0] in [-1, 1].
// Parallelized across lattice sites via OpenMP reduction.
inline double measure_plaquette(const Lattice& lat) {
    double sum = 0.0;
    const double n_plaq = static_cast<double>(lat.vol) * static_cast<double>((ND * (ND - 1)) / 2);

    #pragma omp parallel for reduction(+:sum)
    for (int s = 0; s < lat.vol; s++) {
        double local_sum = 0.0;
        for (int mu = 0; mu < ND - 1; mu++) {
            for (int nu = mu + 1; nu < ND; nu++) {
                SU2 P = mul(lat.U(s, mu),
                            mul(lat.U(lat.fwd[s][mu], nu),
                                mul(dag(lat.U(lat.fwd[s][nu], mu)), dag(lat.U(s, nu)))));
                local_sum += P.q[0];
            }
        }
        sum += local_sum;
    }
    return sum / n_plaq;
}

// Spatially averaged Polyakov loop L_bar = (1/V_3) sum_{x,y,z} (1/2) Tr[prod_t U_3(x,y,z,t)].
// Returns the signed spatial mean per configuration.
// Parallelized across the 3D spatial volume via collapsed OpenMP reduction.
inline double measure_polyakov(const Lattice& lat) {
    double sum = 0.0;
    const int Lx = lat.L[0];
    const int Ly = lat.L[1];
    const int Lz = lat.L[2];
    const int Lt = lat.L[3];

    #pragma omp parallel for collapse(3) reduction(+:sum)
    for (int x = 0; x < Lx; x++) {
        for (int y = 0; y < Ly; y++) {
            for (int z = 0; z < Lz; z++) {
                SU2 loop = lat.U(lat.site_idx(x, y, z, 0), 3);
                for (int t = 1; t < Lt; t++) {
                    loop = mul(loop, lat.U(lat.site_idx(x, y, z, t), 3));
                }
                sum += loop.q[0];
            }
        }
    }
    return sum / static_cast<double>(Lx * Ly * Lz);
}

}  // namespace su2
