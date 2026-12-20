// ================================================================
//  3+1D SU(2) Lattice Gauge Theory — finite-size scaling study
//
//  Algorithm:      Hybrid Kennedy-Pendleton heatbath + Overrelaxation
//  HPC Backend:    Checkerboard-split SoA + Single-Region OpenMP + AVX2
//                  with 64B cache-aligned xoshiro256++ RNGs
//  Error:          Binned jackknife + Madras-Sokal tau_int
//  Output:         <out_dir>/su2_{cold,hot}_L*.csv + benchmark CSVs
// ================================================================

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "su2/benchmarks.hpp"
#include "su2/config.hpp"
#include "su2/kernels.hpp"
#include "su2/kernels_soa.hpp"
#include "su2/lattice.hpp"
#include "su2/lattice_soa.hpp"
#include "su2/observables.hpp"
#include "su2/observables_soa.hpp"
#include "su2/rng.hpp"
#include "su2/statistics.hpp"
#include "su2/su2.hpp"

namespace {

std::string format_beta_tag(double beta) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << beta;
    return oss.str();
}

void write_timeseries_csv(const std::string& path,
                          int n_skip,
                          int sweeps_per_step,
                          const std::vector<double>& P_ts,
                          const std::vector<double>& L_ts) {
    std::ofstream ts_file(path);
    ts_file << "meas,step,sweep,P,L\n";
    ts_file << std::setprecision(10);
    for (std::size_t m = 0; m < P_ts.size(); m++) {
        const long step = static_cast<long>(m + 1) * n_skip;
        const long sweep = step * sweeps_per_step;
        ts_file << m << "," << step << "," << sweep << "," << P_ts[m] << "," << L_ts[m] << "\n";
    }
}

void evaluate_and_record(std::ofstream& summary_file,
                         double beta,
                         int LS,
                         int jk_bin_size,
                         const std::vector<double>& P_ts,
                         const std::vector<double>& L_ts) {
    su2::Res P_res = su2::jackknife(P_ts, jk_bin_size);
    su2::Res L_res, chi_res, U4_res;
    const double vol3 = static_cast<double>(LS) * LS * LS;
    su2::jackknife_derived(L_ts, jk_bin_size, vol3, L_res, chi_res, U4_res);

    std::vector<double> absL_ts(L_ts.size());
    for (std::size_t i = 0; i < L_ts.size(); i++) {
        absL_ts[i] = std::abs(L_ts[i]);
    }
    const double tau_P = su2::integrated_autocorr_time(P_ts);
    const double tau_absL = su2::integrated_autocorr_time(absL_ts);

    summary_file << beta << "," << P_res.mean << "," << P_res.err << ","
                 << L_res.mean << "," << L_res.err << ","
                 << chi_res.mean << "," << chi_res.err << ","
                 << U4_res.mean << "," << U4_res.err << ","
                 << tau_P << "," << tau_absL << "\n";
}

void run_scan(const su2::SimConfig& cfg) {
    const int max_threads = omp_get_max_threads();

    std::vector<su2::CacheAlignedRNG<su2::Xoshiro256PlusPlus>> soa_rngs_cold(
        static_cast<std::size_t>(max_threads));
    std::vector<su2::CacheAlignedRNG<su2::Xoshiro256PlusPlus>> soa_rngs_hot(
        static_cast<std::size_t>(max_threads));

    std::vector<std::mt19937_64> aos_rngs_cold(static_cast<std::size_t>(max_threads));
    std::vector<std::mt19937_64> aos_rngs_hot(static_cast<std::size_t>(max_threads));

    for (int i = 0; i < max_threads; i++) {
        const auto sc = su2::splitmix64_seed(cfg.seed, i);
        const auto sh = su2::splitmix64_seed(cfg.seed ^ 0x9e3779b97f4a7c15ULL, i);
        soa_rngs_cold[static_cast<std::size_t>(i)].seed(sc);
        soa_rngs_hot[static_cast<std::size_t>(i)].seed(sh);
        aos_rngs_cold[static_cast<std::size_t>(i)].seed(sc);
        aos_rngs_hot[static_cast<std::size_t>(i)].seed(sh);
    }

    if (cfg.save_timeseries) {
        std::filesystem::create_directories(cfg.out_dir + "/timeseries");
    }

    const double db = (cfg.n_beta > 1)
                          ? (cfg.beta_max - cfg.beta_min) / static_cast<double>(cfg.n_beta - 1)
                          : 0.0;
    const int sweeps_per_step = cfg.n_hb + cfg.n_or;

    for (int LS : cfg.volumes) {
        const bool use_soa = (cfg.layout == su2::LayoutKind::SoA) && ((LS % 2) == 0);
        std::ofstream file_cold;
        std::ofstream file_hot;

        if (cfg.run_cold) {
            file_cold.open(cfg.out_dir + "/su2_cold_L" + std::to_string(LS) + ".csv");
            file_cold << "beta,P,P_err,L,L_err,chi,chi_err,U4,U4_err,tau_P,tau_absL\n";
        }
        if (cfg.run_hot) {
            file_hot.open(cfg.out_dir + "/su2_hot_L" + std::to_string(LS) + ".csv");
            file_hot << "beta,P,P_err,L,L_err,chi,chi_err,U4,U4_err,tau_P,tau_absL\n";
        }

        std::cout << "\nStarting Scan on " << LS << "^3 x " << cfg.Lt
                  << " [" << cfg.n_hb << " HB + " << cfg.n_or << " OR, "
                  << (use_soa ? "SoA+AVX2" : "AoS") << "]...\n";

        for (int ib = 0; ib < cfg.n_beta; ib++) {
            const double beta = cfg.beta_min + static_cast<double>(ib) * db;
            const std::string btag = format_beta_tag(beta);

            if (cfg.run_cold) {
                std::vector<double> P_ts(static_cast<std::size_t>(cfg.n_meas));
                std::vector<double> L_ts(static_cast<std::size_t>(cfg.n_meas));

                if (use_soa) {
                    su2::LatticeSoA lat_c(LS, LS, LS, cfg.Lt);
                    for (int sw = 0; sw < cfg.n_therm; sw++) {
                        su2::hybrid_step_soa(lat_c, beta, cfg.n_hb, cfg.n_or, soa_rngs_cold);
                    }
                    for (int m = 0; m < cfg.n_meas; m++) {
                        for (int sk = 0; sk < cfg.n_skip; sk++) {
                            su2::hybrid_step_soa(lat_c, beta, cfg.n_hb, cfg.n_or, soa_rngs_cold);
                        }
                        P_ts[static_cast<std::size_t>(m)] = su2::measure_plaquette_soa(lat_c);
                        L_ts[static_cast<std::size_t>(m)] = su2::measure_polyakov_soa(lat_c);
                    }
                } else {
                    su2::Lattice lat_c(LS, LS, LS, cfg.Lt);
                    lat_c.cold_start();
                    for (int sw = 0; sw < cfg.n_therm; sw++) {
                        su2::hybrid_step_parallel(lat_c, beta, cfg.n_hb, cfg.n_or, aos_rngs_cold);
                    }
                    for (int m = 0; m < cfg.n_meas; m++) {
                        for (int sk = 0; sk < cfg.n_skip; sk++) {
                            su2::hybrid_step_parallel(lat_c, beta, cfg.n_hb, cfg.n_or, aos_rngs_cold);
                        }
                        P_ts[static_cast<std::size_t>(m)] = su2::measure_plaquette(lat_c);
                        L_ts[static_cast<std::size_t>(m)] = su2::measure_polyakov(lat_c);
                    }
                }

                evaluate_and_record(file_cold, beta, LS, cfg.jk_bin_size, P_ts, L_ts);
                if (cfg.save_timeseries) {
                    write_timeseries_csv(cfg.out_dir + "/timeseries/ts_cold_L" +
                                             std::to_string(LS) + "_b" + btag + ".csv",
                                         cfg.n_skip, sweeps_per_step, P_ts, L_ts);
                }
            }

            if (cfg.run_hot) {
                std::vector<double> P_ts(static_cast<std::size_t>(cfg.n_meas));
                std::vector<double> L_ts(static_cast<std::size_t>(cfg.n_meas));

                if (use_soa) {
                    su2::LatticeSoA lat_h(LS, LS, LS, cfg.Lt);
                    lat_h.hot_start_parallel(soa_rngs_hot);
                    for (int sw = 0; sw < cfg.n_therm; sw++) {
                        su2::hybrid_step_soa(lat_h, beta, cfg.n_hb, cfg.n_or, soa_rngs_hot);
                    }
                    for (int m = 0; m < cfg.n_meas; m++) {
                        for (int sk = 0; sk < cfg.n_skip; sk++) {
                            su2::hybrid_step_soa(lat_h, beta, cfg.n_hb, cfg.n_or, soa_rngs_hot);
                        }
                        P_ts[static_cast<std::size_t>(m)] = su2::measure_plaquette_soa(lat_h);
                        L_ts[static_cast<std::size_t>(m)] = su2::measure_polyakov_soa(lat_h);
                    }
                } else {
                    su2::Lattice lat_h(LS, LS, LS, cfg.Lt);
                    lat_h.hot_start(aos_rngs_hot[0]);
                    for (int sw = 0; sw < cfg.n_therm; sw++) {
                        su2::hybrid_step_parallel(lat_h, beta, cfg.n_hb, cfg.n_or, aos_rngs_hot);
                    }
                    for (int m = 0; m < cfg.n_meas; m++) {
                        for (int sk = 0; sk < cfg.n_skip; sk++) {
                            su2::hybrid_step_parallel(lat_h, beta, cfg.n_hb, cfg.n_or, aos_rngs_hot);
                        }
                        P_ts[static_cast<std::size_t>(m)] = su2::measure_plaquette(lat_h);
                        L_ts[static_cast<std::size_t>(m)] = su2::measure_polyakov(lat_h);
                    }
                }

                evaluate_and_record(file_hot, beta, LS, cfg.jk_bin_size, P_ts, L_ts);
                if (cfg.save_timeseries) {
                    write_timeseries_csv(cfg.out_dir + "/timeseries/ts_hot_L" +
                                             std::to_string(LS) + "_b" + btag + ".csv",
                                         cfg.n_skip, sweeps_per_step, P_ts, L_ts);
                }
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
        su2::run_benchmark(cfg.out_dir, cfg.bench_ls, cfg.bench_lt, cfg.bench_sweeps,
                           cfg.bench_beta, cfg.n_hb, cfg.n_or, cfg.layout);
    }
    if (cfg.mode == su2::RunMode::Roofline) {
        su2::run_roofline_suite(cfg.out_dir, cfg.bench_beta, cfg.n_hb, cfg.n_or);
    }

    return 0;
}
