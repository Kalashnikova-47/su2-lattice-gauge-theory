# SU(2) Lattice Gauge Theory

A C++17 / OpenMP implementation of **3+1D pure $SU(2)$ lattice gauge theory** using Monte Carlo methods to study the finite-temperature deconfinement phase transition and finite-size scaling.

## Features

- **Physics & Algorithms:**
  - Unit-quaternion $SU(2)$ gauge field representation.
  - Plaquette, Polyakov loop, connected susceptibility ($\chi_L$), and Binder cumulant ($U_4$).
  - Joint binned jackknife error analysis preserving inter-observable covariance.
  - Hot (random) and cold (identity) start ensembles.
- **Performance & Tooling:**
  - Race-free checkerboard (even/odd) lattice decomposition with OpenMP parallelization.
  - 64-bit `splitmix64`-seeded `std::mt19937_64` per-thread RNGs.
  - CLI-configurable parameter scans and strong-scaling MLUPS benchmarks.
  - CMake + CTest physics verification suite (gauge invariance, unitarity, asymptotic limits, statistics).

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
    └── LQCD.pdf
```
