# SU(2) Lattice Gauge Theory

A C++17 / OpenMP implementation of **3+1D pure $SU(2)$ lattice gauge theory** using Monte Carlo methods to study the finite-temperature deconfinement phase transition and finite-size scaling.

## Features

- **Physics & Algorithms:**
  - Unit-quaternion $SU(2)$ gauge field representation.
  - Hybrid Creutz / **Kennedy–Pendleton (1985)** exact heatbath with trig-free **Marsaglia $S^2$** vector reconstruction.
  - **Microcanonical Overrelaxation (OR)** via Cayley–Hamilton Householder reflection (`1 HB + N_OR` hybrid schedule) to suppress critical slowing down near $\beta_c$.
  - Plaquette, Polyakov loop, connected susceptibility ($\chi_L$), and Binder cumulant ($U_4$).
  - Joint binned jackknife error analysis, **Madras–Sokal integrated autocorrelation time ($\tau_{\text{int}}$)**, and optional raw Markov-chain trajectory streaming (`--save-timeseries`).
  - Hot (random) and cold (identity) start ensembles.
- **Performance & Tooling:**
  - **Checkerboard-split Structure-of-Arrays (`LatticeSoA`)** with 64-byte-aligned planes, NUMA first-touch page placement, and division-free 1D row-shift tables.
  - **Single-region OpenMP** slab scheduling + **AVX2/FMA 4-site vectorization** (`kernels_soa.hpp`, `observables_soa.hpp`), reaching **141.7 MLUPS (57.6 GFLOP/s)** on 8 Zen 3 cores.
  - 64B cache-line-aligned **`xoshiro256++`** per-thread RNGs and stateless counter-based **`Philox4x32-10`** (*Random123* KAT-verified) thread-invariant streams.
  - CLI-configurable parameter scans (`--layout soa|aos`), strong-scaling benchmarks, and multi-volume L1/L2/L3/DRAM Roofline suite (`--mode roofline`).
  - CMake + CTest verification suite (`physics_invariants`, `statistics_estimators`, `rng_streams`, `hpc_soa_layout`).

## Engineering & Physics Progression Guides

Each tier documents the physical/architectural motivation, derivations, worked examples, empirical benchmarks, and exercises:
- **[Tier 2 — Monte Carlo Dynamics & Algorithmic Physics](docs/tiers/tier2_mcmc_dynamics.md)** *(Kennedy–Pendleton, Overrelaxation, Critical Slowing Down & $\tau_{\text{int}}$)*
- **[Tier 3 — Node-Level HPC & Hardware Sympathy](docs/tiers/tier3_node_hpc.md)** *(Checkerboard SoA, Single-Region OpenMP, AVX2 SIMD, Fast RNGs & Cache/DRAM Roofline)*

## Prerequisites

- A C++17 compiler (`g++` or `clang++`) with OpenMP support.
- CMake ($\ge 3.16$).
- Python 3.x with `matplotlib`, `numpy`, and `pandas` (for analysis scripts).

## Build & Test

```bash
make test
./build/su2_sim --help
```

## Structure

```text
.
├── CMakeLists.txt
├── Makefile
├── include/su2/
│   ├── benchmarks.hpp
│   ├── config.hpp
│   ├── kernels.hpp
│   ├── kernels_soa.hpp
│   ├── lattice.hpp
│   ├── lattice_soa.hpp
│   ├── observables.hpp
│   ├── observables_soa.hpp
│   ├── rng.hpp
│   ├── statistics.hpp
│   └── su2.hpp
├── src/
│   └── main.cpp
├── tests/
│   ├── test_hpc_soa.cpp
│   ├── test_physics.cpp
│   ├── test_rng.cpp
│   └── test_statistics.cpp
├── analysis/
│   ├── plot_cold.py
│   └── plot_hot.py
├── results/
│   ├── raw/
│   ├── processed/
│   └── figures/
└── docs/
    ├── LQCD.pdf
    └── tiers/
        ├── tier2_mcmc_dynamics.md
        └── tier3_node_hpc.md
```
