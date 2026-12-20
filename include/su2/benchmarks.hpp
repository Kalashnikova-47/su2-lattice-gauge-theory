#pragma once

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

#include "config.hpp"
#include "kernels.hpp"
#include "kernels_soa.hpp"
#include "lattice.hpp"
#include "lattice_soa.hpp"
#include "rng.hpp"
#include "su2.hpp"

namespace su2 {

namespace detail_bench {

// Arithmetic & memory traffic accounting per link update:
//   - 6-staple quaternion sum: 12 quaternion muls (28 FLOPs each) + 6 quaternion adds (4 FLOPs) = 360 FLOPs
//   - Overrelaxation reflection + reunitarize: 37 FLOPs -> 397 FLOPs/link
//   - Kennedy-Pendleton heatbath + Marsaglia S^2 + mul + reunitarize: ~85 FLOPs -> 445 FLOPs/link
//   - Logical stencil memory traffic (18 neighbor link reads + 1 link read + 1 link write): 20 * 32B = 640 B/link
inline constexpr double FLOPS_PER_HB_LINK = 445.0;
inline constexpr double FLOPS_PER_OR_LINK = 397.0;
inline constexpr double STENCIL_BYTES_PER_LINK = 640.0;

inline double step_flops_per_site_dir(int n_hb, int n_or) noexcept {
    return n_hb * FLOPS_PER_HB_LINK + n_or * FLOPS_PER_OR_LINK;
}

inline double time_aos_steps(const Lattice& ref_lat,
                             int threads,
                             int warmup_steps,
                             int timed_steps,
                             double beta,
                             int n_hb,
                             int n_or) {
    const int prev_threads = omp_get_max_threads();
    omp_set_num_threads(threads);

    std::vector<std::mt19937_64> rngs(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; i++) {
        rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(123456ULL, i));
    }

    Lattice lat = ref_lat;
    for (int i = 0; i < warmup_steps; i++) {
        hybrid_step_parallel(lat, beta, n_hb, n_or, rngs);
    }

    const double t0 = omp_get_wtime();
    for (int i = 0; i < timed_steps; i++) {
        hybrid_step_parallel(lat, beta, n_hb, n_or, rngs);
    }
    const double dt = omp_get_wtime() - t0;

    omp_set_num_threads(prev_threads);
    return dt;
}

inline double time_soa_steps(const LatticeSoA& ref_lat,
                             int threads,
                             int warmup_steps,
                             int timed_steps,
                             double beta,
                             int n_hb,
                             int n_or) {
    const int prev_threads = omp_get_max_threads();
    omp_set_num_threads(threads);

    std::vector<CacheAlignedRNG<Xoshiro256PlusPlus>> rngs(static_cast<std::size_t>(threads));
    for (int i = 0; i < threads; i++) {
        rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(123456ULL, i));
    }

    LatticeSoA lat = ref_lat;
    for (int i = 0; i < warmup_steps; i++) {
        hybrid_step_soa(lat, beta, n_hb, n_or, rngs);
    }

    const double t0 = omp_get_wtime();
    for (int i = 0; i < timed_steps; i++) {
        hybrid_step_soa(lat, beta, n_hb, n_or, rngs);
    }
    const double dt = omp_get_wtime() - t0;

    omp_set_num_threads(prev_threads);
    return dt;
}

}  // namespace detail_bench

// Strong-scaling benchmark across OpenMP thread counts for the selected layout.
inline void run_benchmark(const std::string& out_dir = "results/raw",
                          int ls = 16,
                          int lt = 4,
                          int sweeps = 200,
                          double beta = 2.30,
                          int n_hb = 1,
                          int n_or = 4,
                          LayoutKind layout = LayoutKind::SoA) {
    const int warmup_steps = std::max(5, sweeps / 10);
    const int therm_steps = 40;
    const int max_threads = omp_get_max_threads();

    if (layout == LayoutKind::SoA && (ls % 2 != 0)) {
        layout = LayoutKind::AoS;
    }

    Lattice ref_aos(ls, ls, ls, lt);
    ref_aos.cold_start();
    {
        std::vector<std::mt19937_64> rngs(static_cast<std::size_t>(max_threads));
        for (int i = 0; i < max_threads; i++) {
            rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(123456ULL, i));
        }
        for (int i = 0; i < therm_steps; i++) {
            hybrid_step_parallel(ref_aos, beta, n_hb, n_or, rngs);
        }
    }
    LatticeSoA ref_soa = LatticeSoA::from_aos(ref_aos);

    const std::string csv_path = out_dir + "/benchmark.csv";
    std::ofstream bfile(csv_path);
    bfile << "Threads,Time,Speedup,Efficiency,MLUPS,GFLOPS,Stencil_GBps\n";

    double time_1_thread = 0.0;
    const std::vector<int> thread_counts = {1, 2, 4, 8, 12, 16};
    const double sweeps_per_step = static_cast<double>(n_hb + n_or);
    const double site_dirs = static_cast<double>(sweeps) * static_cast<double>(ref_aos.vol) * static_cast<double>(ND);
    const double total_links_updated = site_dirs * sweeps_per_step;
    const double total_flops = site_dirs * detail_bench::step_flops_per_site_dir(n_hb, n_or);
    const double total_bytes = total_links_updated * detail_bench::STENCIL_BYTES_PER_LINK;

    std::cout << "\n>>> Starting Strong-Scaling Benchmark ("
              << (layout == LayoutKind::SoA ? "SoA+AVX2" : "AoS") << ", "
              << ls << "^3 x " << lt << ", " << sweeps << " steps ["
              << n_hb << " HB + " << n_or << " OR])...\n";

    for (int t : thread_counts) {
        if (t > max_threads) continue;

        const double time_taken =
            (layout == LayoutKind::SoA)
                ? detail_bench::time_soa_steps(ref_soa, t, warmup_steps, sweeps, beta, n_hb, n_or)
                : detail_bench::time_aos_steps(ref_aos, t, warmup_steps, sweeps, beta, n_hb, n_or);

        if (t == 1) time_1_thread = time_taken;
        const double speedup = time_1_thread / time_taken;
        const double efficiency = (speedup / static_cast<double>(t)) * 100.0;
        const double mlups = (total_links_updated / time_taken) * 1e-6;
        const double gflops = (total_flops / time_taken) * 1e-9;
        const double gbps = (total_bytes / time_taken) * 1e-9;

        bfile << t << "," << time_taken << "," << speedup << "," << efficiency
              << "," << mlups << "," << gflops << "," << gbps << "\n";
        std::cout << "  Threads: " << std::setw(2) << t
                  << " | Time: " << std::fixed << std::setprecision(4) << time_taken
                  << "s | Eff: " << std::setprecision(1) << efficiency
                  << "% | " << std::setprecision(2) << mlups << " MLUPS | "
                  << gflops << " GFLOP/s | " << gbps << " GB/s\n";
    }
}

// Comprehensive Tier 3 Node-HPC benchmark suite:
//   1. Head-to-head AoS (Tier 2) vs. SoA+AVX2 (Tier 3) strong scaling on 16^3 x 4.
//   2. Multi-volume Roofline & cache-hierarchy sweep across L = 8 -> 32 (L1/L2 -> L3 -> DRAM).
inline void run_roofline_suite(const std::string& out_dir = "results/raw",
                               double beta = 2.30,
                               int n_hb = 1,
                               int n_or = 4) {
    const int max_threads = omp_get_max_threads();
    const double sweeps_per_step = static_cast<double>(n_hb + n_or);

    // Part 1: Strong-scaling comparison on 16^3 x 4 (2.0 MiB gauge links)
    {
        const int ls = 16, lt = 4, steps = 120, warmup = 12;
        Lattice ref_aos(ls, ls, ls, lt);
        ref_aos.cold_start();
        {
            std::vector<std::mt19937_64> rngs(static_cast<std::size_t>(max_threads));
            for (int i = 0; i < max_threads; i++) rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(77ULL, i));
            for (int i = 0; i < 25; i++) hybrid_step_parallel(ref_aos, beta, n_hb, n_or, rngs);
        }
        LatticeSoA ref_soa = LatticeSoA::from_aos(ref_aos);

        std::ofstream cmp_file(out_dir + "/benchmark_comparison.csv");
        cmp_file << "Threads,AoS_Time,AoS_MLUPS,SoA_Time,SoA_MLUPS,SoA_GFLOPS,SoA_Stencil_GBps,Kernel_Speedup\n";

        const double site_dirs = static_cast<double>(steps) * ref_aos.vol * ND;
        const double total_links = site_dirs * sweeps_per_step;
        const double total_flops = site_dirs * detail_bench::step_flops_per_site_dir(n_hb, n_or);
        const double total_bytes = total_links * detail_bench::STENCIL_BYTES_PER_LINK;

        std::cout << "\n>>> [1/2] Strong-Scaling Comparison: AoS (Tier 2) vs. SoA+AVX2 (Tier 3) on 16^3 x 4\n";
        for (int t : {1, 2, 4, 8, 12, 16}) {
            if (t > max_threads) continue;
            const double dt_aos = detail_bench::time_aos_steps(ref_aos, t, warmup, steps, beta, n_hb, n_or);
            const double dt_soa = detail_bench::time_soa_steps(ref_soa, t, warmup, steps, beta, n_hb, n_or);

            const double mlups_aos = (total_links / dt_aos) * 1e-6;
            const double mlups_soa = (total_links / dt_soa) * 1e-6;
            const double gflops_soa = (total_flops / dt_soa) * 1e-9;
            const double gbps_soa = (total_bytes / dt_soa) * 1e-9;
            const double gain = dt_aos / dt_soa;

            cmp_file << t << "," << dt_aos << "," << mlups_aos << ","
                     << dt_soa << "," << mlups_soa << "," << gflops_soa << ","
                     << gbps_soa << "," << gain << "\n";

            std::cout << "  T=" << std::setw(2) << t
                      << " | AoS: " << std::fixed << std::setprecision(2) << std::setw(6) << mlups_aos << " MLUPS"
                      << " | SoA+AVX2: " << std::setw(7) << mlups_soa << " MLUPS ("
                      << gflops_soa << " GFLOP/s, " << gbps_soa << " GB/s)"
                      << " | Gain: " << gain << "x\n";
        }
    }

    // Part 2: Cache-residency & DRAM Roofline volume sweep at 8 physical cores
    {
        struct VolSpec { int ls; int lt; int steps; };
        const std::vector<VolSpec> specs = {
            {8, 4, 600},
            {12, 4, 250},
            {16, 4, 120},
            {20, 6, 40},
            {24, 8, 20},
            {32, 8, 10}
        };
        const int bench_threads = std::min(8, max_threads);

        std::ofstream vol_file(out_dir + "/roofline_volumes.csv");
        vol_file << "Ls,Lt,Sites,SoA_MiB,AoS_MiB,AoS_MLUPS,SoA_MLUPS,Speedup_vs_AoS,SoA_GFLOPS,SoA_Stencil_GBps\n";

        std::cout << "\n>>> [2/2] Cache-to-DRAM Volume Sweep (" << bench_threads << " threads, ["
                  << n_hb << " HB + " << n_or << " OR])\n";

        for (const auto& sp : specs) {
            const int warmup = std::max(2, sp.steps / 10);
            Lattice ref_aos(sp.ls, sp.ls, sp.ls, sp.lt);
            ref_aos.cold_start();
            {
                std::vector<std::mt19937_64> rngs(static_cast<std::size_t>(max_threads));
                for (int i = 0; i < max_threads; i++) rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(99ULL, i));
                for (int i = 0; i < 5; i++) hybrid_step_parallel(ref_aos, beta, n_hb, n_or, rngs);
            }
            LatticeSoA ref_soa = LatticeSoA::from_aos(ref_aos);

            const double dt_aos = detail_bench::time_aos_steps(ref_aos, bench_threads, warmup, sp.steps, beta, n_hb, n_or);
            const double dt_soa = detail_bench::time_soa_steps(ref_soa, bench_threads, warmup, sp.steps, beta, n_hb, n_or);

            const double site_dirs = static_cast<double>(sp.steps) * ref_aos.vol * ND;
            const double total_links = site_dirs * sweeps_per_step;
            const double total_flops = site_dirs * detail_bench::step_flops_per_site_dir(n_hb, n_or);
            const double total_bytes = total_links * detail_bench::STENCIL_BYTES_PER_LINK;

            const double soa_mib = (static_cast<double>(ref_soa.total_doubles) * sizeof(double)) / (1024.0 * 1024.0);
            // AoS footprint includes links (128 B/site) + fwd/bwd (32 B/site) + even/odd (4 B/site) = 164 B/site
            const double aos_mib = (static_cast<double>(ref_aos.vol) * 164.0) / (1024.0 * 1024.0);

            const double mlups_aos = (total_links / dt_aos) * 1e-6;
            const double mlups_soa = (total_links / dt_soa) * 1e-6;
            const double gflops_soa = (total_flops / dt_soa) * 1e-9;
            const double gbps_soa = (total_bytes / dt_soa) * 1e-9;
            const double gain = mlups_soa / mlups_aos;

            vol_file << sp.ls << "," << sp.lt << "," << ref_aos.vol << ","
                     << soa_mib << "," << aos_mib << ","
                     << mlups_aos << "," << mlups_soa << "," << gain << ","
                     << gflops_soa << "," << gbps_soa << "\n";

            std::cout << "  " << std::setw(2) << sp.ls << "^3 x " << sp.lt
                      << " (" << std::fixed << std::setprecision(2) << std::setw(5) << soa_mib << " MiB SoA vs "
                      << std::setw(5) << aos_mib << " MiB AoS)"
                      << " | AoS: " << std::setw(6) << mlups_aos << " MLUPS"
                      << " | SoA: " << std::setw(7) << mlups_soa << " MLUPS (" << gain << "x, "
                      << gflops_soa << " GFLOP/s, " << gbps_soa << " GB/s)\n";
        }
    }
}

}  // namespace su2
