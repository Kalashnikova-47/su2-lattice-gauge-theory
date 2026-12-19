#pragma once

#include <fstream>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>
#include "kernels.hpp"
#include "lattice.hpp"
#include "su2.hpp"

namespace su2 {

// Strong-scaling benchmark across OpenMP thread counts.
// Pre-thermalizes a reference lattice once, then clones it before each thread
// count so every thread configuration faces identical staple distributions.
inline void run_benchmark(const std::string& out_dir = "results/raw",
                          int ls = 12,
                          int lt = 4,
                          int sweeps = 500,
                          double beta = 2.30,
                          int n_hb = 1,
                          int n_or = 4) {
    const int warmup_sweeps = 20;
    const int therm_sweeps = 100;

    Lattice ref_lat(ls, ls, ls, lt);
    ref_lat.cold_start();

    int max_threads = omp_get_max_threads();
    std::vector<std::mt19937_64> rngs(static_cast<std::size_t>(max_threads));
    for (int i = 0; i < max_threads; i++) {
        rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(123456ULL, i));
    }

    for (int i = 0; i < therm_sweeps; i++) {
        hybrid_step_parallel(ref_lat, beta, n_hb, n_or, rngs);
    }

    std::string csv_path = out_dir + "/benchmark.csv";
    std::ofstream bfile(csv_path);
    bfile << "Threads,Time,Speedup,Efficiency,MLUPS\n";

    double time_1_thread = 0.0;
    const std::vector<int> thread_counts = {1, 2, 4, 8, 12, 16};
    const double sweeps_per_step = static_cast<double>(n_hb + n_or);
    const double total_links_updated =
        static_cast<double>(sweeps) * sweeps_per_step * static_cast<double>(ref_lat.vol) * static_cast<double>(ND);

    std::cout << "\n>>> Starting Performance Benchmark (" << ls << "^3 x " << lt
              << ", " << sweeps << " hybrid steps [" << n_hb << " HB + " << n_or << " OR])...\n";

    int prev_threads = omp_get_max_threads();
    for (int t : thread_counts) {
        if (t > max_threads) continue;

        Lattice lat = ref_lat;
        for (int i = 0; i < max_threads; i++) {
            rngs[static_cast<std::size_t>(i)].seed(splitmix64_seed(123456ULL, i));
        }

        omp_set_num_threads(t);
        for (int i = 0; i < warmup_sweeps; i++) {
            hybrid_step_parallel(lat, beta, n_hb, n_or, rngs);
        }

        double start_time = omp_get_wtime();
        for (int i = 0; i < sweeps; i++) {
            hybrid_step_parallel(lat, beta, n_hb, n_or, rngs);
        }
        double time_taken = omp_get_wtime() - start_time;

        if (t == 1) time_1_thread = time_taken;
        double speedup = time_1_thread / time_taken;
        double efficiency = (speedup / static_cast<double>(t)) * 100.0;
        double mlups = (total_links_updated / time_taken) * 1e-6;

        bfile << t << "," << time_taken << "," << speedup << "," << efficiency << "," << mlups << "\n";
        std::cout << "  Threads: " << t << " | Time: " << time_taken
                  << "s | Efficiency: " << efficiency << "% | " << mlups << " MLUPS\n";
    }
    omp_set_num_threads(prev_threads);
}

}  // namespace su2
