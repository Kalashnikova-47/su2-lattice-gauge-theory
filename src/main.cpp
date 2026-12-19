// ================================================================
//  3+1D SU(2) Lattice Gauge Theory — finite-size scaling study
//
//  Algorithm:      Heatbath (checkerboard OpenMP decomposition)
//  RNG:            std::mt19937_64 seeded via splitmix64
//  Error:          Binned jackknife
//  Output:         <out_dir>/su2_{cold,hot}_L*.csv + benchmark.csv
// ================================================================

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <string>
#include <vector>

#include "su2/benchmarks.hpp"
#include "su2/config.hpp"
#include "su2/kernels.hpp"
#include "su2/lattice.hpp"
#include "su2/observables.hpp"
#include "su2/statistics.hpp"
#include "su2/su2.hpp"

namespace {

void run_scan(const su2::SimConfig& cfg) {
    const int max_threads = omp_get_max_threads();
    std::vector<std::mt19937_64> rngs_cold(static_cast<std::size_t>(max_threads));
    std::vector<std::mt19937_64> rngs_hot(static_cast<std::size_t>(max_threads));

    for (int i = 0; i < max_threads; i++) {
        rngs_cold[static_cast<std::size_t>(i)].seed(su2::splitmix64_seed(cfg.seed, i));
        rngs_hot[static_cast<std::size_t>(i)].seed(
            su2::splitmix64_seed(cfg.seed ^ 0x9e3779b97f4a7c15ULL, i));
    }

    const double db = (cfg.n_beta > 1)
                          ? (cfg.beta_max - cfg.beta_min) / static_cast<double>(cfg.n_beta - 1)
                          : 0.0;

    for (int LS : cfg.volumes) {
        std::ofstream file_cold;
        std::ofstream file_hot;

        if (cfg.run_cold) {
            file_cold.open(cfg.out_dir + "/su2_cold_L" + std::to_string(LS) + ".csv");
            file_cold << "beta,P,P_err,L,L_err,chi,chi_err,U4,U4_err\n";
        }
        if (cfg.run_hot) {
            file_hot.open(cfg.out_dir + "/su2_hot_L" + std::to_string(LS) + ".csv");
            file_hot << "beta,P,P_err,L,L_err,chi,chi_err,U4,U4_err\n";
        }

        std::cout << "\nStarting Scan on " << LS << "^3 x " << cfg.Lt
                  << " [" << cfg.n_hb << " HB + " << cfg.n_or << " OR]...\n";

        for (int ib = 0; ib < cfg.n_beta; ib++) {
            const double beta = cfg.beta_min + static_cast<double>(ib) * db;

            if (cfg.run_cold) {
                su2::Lattice lat_c(LS, LS, LS, cfg.Lt);
                lat_c.cold_start();
                for (int sw = 0; sw < cfg.n_therm; sw++) {
                    su2::hybrid_step_parallel(lat_c, beta, cfg.n_hb, cfg.n_or, rngs_cold);
                }

                std::vector<double> P_ts(static_cast<std::size_t>(cfg.n_meas));
                std::vector<double> L_ts(static_cast<std::size_t>(cfg.n_meas));
                for (int m = 0; m < cfg.n_meas; m++) {
                    for (int sk = 0; sk < cfg.n_skip; sk++) {
                        su2::hybrid_step_parallel(lat_c, beta, cfg.n_hb, cfg.n_or, rngs_cold);
                    }
                    P_ts[static_cast<std::size_t>(m)] = su2::measure_plaquette(lat_c);
                    L_ts[static_cast<std::size_t>(m)] = su2::measure_polyakov(lat_c);
                }

                su2::Res P_res = su2::jackknife(P_ts, cfg.jk_bin_size);
                su2::Res L_res, chi_res, U4_res;
                const double vol3 = static_cast<double>(LS) * LS * LS;
                su2::jackknife_derived(L_ts, cfg.jk_bin_size, vol3, L_res, chi_res, U4_res);

                file_cold << beta << "," << P_res.mean << "," << P_res.err << ","
                          << L_res.mean << "," << L_res.err << ","
                          << chi_res.mean << "," << chi_res.err << ","
                          << U4_res.mean << "," << U4_res.err << "\n";
            }

            if (cfg.run_hot) {
                su2::Lattice lat_h(LS, LS, LS, cfg.Lt);
                lat_h.hot_start(rngs_hot[0]);
                for (int sw = 0; sw < cfg.n_therm; sw++) {
                    su2::hybrid_step_parallel(lat_h, beta, cfg.n_hb, cfg.n_or, rngs_hot);
                }

                std::vector<double> P_ts(static_cast<std::size_t>(cfg.n_meas));
                std::vector<double> L_ts(static_cast<std::size_t>(cfg.n_meas));
                for (int m = 0; m < cfg.n_meas; m++) {
                    for (int sk = 0; sk < cfg.n_skip; sk++) {
                        su2::hybrid_step_parallel(lat_h, beta, cfg.n_hb, cfg.n_or, rngs_hot);
                    }
                    P_ts[static_cast<std::size_t>(m)] = su2::measure_plaquette(lat_h);
                    L_ts[static_cast<std::size_t>(m)] = su2::measure_polyakov(lat_h);
                }

                su2::Res P_res = su2::jackknife(P_ts, cfg.jk_bin_size);
                su2::Res L_res, chi_res, U4_res;
                const double vol3 = static_cast<double>(LS) * LS * LS;
                su2::jackknife_derived(L_ts, cfg.jk_bin_size, vol3, L_res, chi_res, U4_res);

                file_hot << beta << "," << P_res.mean << "," << P_res.err << ","
                         << L_res.mean << "," << L_res.err << ","
                         << chi_res.mean << "," << chi_res.err << ","
                         << U4_res.mean << "," << U4_res.err << "\n";
            }

            std::cout << "\r  Beta: " << std::fixed << std::setprecision(3) << beta
                      << " | " << std::setw(3) << static_cast<int>(100.0 * (ib + 1) / cfg.n_beta)
                      << "% complete" << std::flush;
        }
        std::cout << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    su2::SimConfig cfg;
    if (!su2::parse_args(argc, argv, cfg)) {
        return (argc > 1 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) ? 0 : 1;
    }

    std::filesystem::create_directories(cfg.out_dir);

    if (cfg.mode == su2::RunMode::All || cfg.mode == su2::RunMode::ScanOnly) {
        run_scan(cfg);
    }
    if (cfg.mode == su2::RunMode::All || cfg.mode == su2::RunMode::BenchmarkOnly) {
        su2::run_benchmark(cfg.out_dir, cfg.bench_ls, cfg.bench_lt, cfg.bench_sweeps, cfg.bench_beta, cfg.n_hb, cfg.n_or);
    }

    return 0;
}
