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
  - Race-free checkerboard (even/odd) lattice decomposition and OpenMP-parallelized observable reductions.
  - 64-bit `splitmix64`-seeded `std::mt19937_64` per-thread RNGs.
  - CLI-configurable parameter scans and strong-scaling MLUPS benchmarks.
  - CMake + CTest physics verification suite (gauge invariance, unitarity, single-link Bessel moments, OR conservation, asymptotic limits, statistics).

## Engineering & Physics Progression Guides

Each tier documents the physical motivation, mathematical derivations, worked examples, empirical benchmarks, and exercises:
- **[Tier 2 — Monte Carlo Dynamics & Algorithmic Physics](docs/tiers/tier2_mcmc_dynamics.md)** *(Kennedy–Pendleton, Overrelaxation, Critical Slowing Down & $\tau_{\text{int}}$)*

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
│   ├── lattice.hpp
│   ├── observables.hpp
│   ├── statistics.hpp
│   └── su2.hpp
├── src/
│   └── main.cpp
├── tests/
│   ├── test_physics.cpp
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
        └── tier2_mcmc_dynamics.md
```
