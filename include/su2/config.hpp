#pragma once

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace su2 {

enum class RunMode {
    All,
    ScanOnly,
    BenchmarkOnly,
    Roofline
};

enum class LayoutKind {
    SoA,
    AoS
};

struct SimConfig {
    std::vector<int> volumes = {8, 12, 16};
    int Lt = 4;
    int n_therm = 1000;
    int n_meas = 500;
    int n_skip = 5;
    int n_hb = 1;
    int n_or = 4;
    int jk_bin_size = 20;
    double beta_min = 2.10;
    double beta_max = 2.60;
    int n_beta = 51;
    std::uint64_t seed = 123456789ULL;
    std::string out_dir = "results/raw";
    RunMode mode = RunMode::All;
    LayoutKind layout = LayoutKind::SoA;
    bool run_cold = true;
    bool run_hot = true;
    bool save_timeseries = false;
    int bench_ls = 16;
    int bench_lt = 4;
    int bench_sweeps = 200;
    double bench_beta = 2.30;
};

inline void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Options:\n"
        << "  --Ls <a,b,c>        Comma-separated spatial sizes (default: 8,12,16)\n"
        << "  --Lt <int>          Temporal extent (default: 4)\n"
        << "  --beta-min <float>  Minimum coupling beta (default: 2.10)\n"
        << "  --beta-max <float>  Maximum coupling beta (default: 2.60)\n"
        << "  --n-beta <int>      Number of beta points (default: 51)\n"
        << "  --therm <int>       Thermalization steps (default: 1000)\n"
        << "  --meas <int>        Number of measurements per beta (default: 500)\n"
        << "  --skip <int>        Compound steps between measurements (default: 5)\n"
        << "  --n-hb <int>        Heatbath sweeps per compound step (default: 1)\n"
        << "  --n-or <int>        Overrelaxation sweeps per compound step (default: 4)\n"
        << "  --bin-size <int>    Jackknife bin size (default: 20)\n"
        << "  --seed <uint64>     Base 64-bit RNG seed (default: 123456789)\n"
        << "  --out-dir <path>    Output directory for CSVs (default: results/raw)\n"
        << "  --layout <soa|aos>  Memory/kernel backend (default: soa)\n"
        << "  --mode <all|scan|benchmark|roofline>  Execution mode (default: all)\n"
        << "  --cold-only         Run only cold-start ensemble\n"
        << "  --hot-only          Run only hot-start ensemble\n"
        << "  --save-timeseries   Stream raw per-measurement (P, L) trajectories to CSV\n"
        << "  --bench-ls <int>    Benchmark spatial size (default: 16)\n"
        << "  --bench-sweeps <int> Benchmark compound steps per thread count (default: 200)\n"
        << "  -h, --help          Show this help message\n";
}

inline std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

inline bool parse_args(int argc, char** argv, SimConfig& cfg) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return false;
        } else if (arg == "--Ls") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.volumes = parse_int_list(v);
            if (cfg.volumes.empty()) {
                std::cerr << "Error: --Ls requires at least one integer\n";
                return false;
            }
        } else if (arg == "--Lt") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.Lt = std::stoi(v);
        } else if (arg == "--beta-min") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.beta_min = std::stod(v);
        } else if (arg == "--beta-max") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.beta_max = std::stod(v);
        } else if (arg == "--n-beta") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.n_beta = std::stoi(v);
        } else if (arg == "--therm") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.n_therm = std::stoi(v);
        } else if (arg == "--meas") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.n_meas = std::stoi(v);
        } else if (arg == "--skip") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.n_skip = std::stoi(v);
        } else if (arg == "--n-hb") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.n_hb = std::stoi(v);
        } else if (arg == "--n-or") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.n_or = std::stoi(v);
        } else if (arg == "--bin-size") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.jk_bin_size = std::stoi(v);
        } else if (arg == "--seed") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.seed = std::stoull(v);
        } else if (arg == "--out-dir") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.out_dir = v;
        } else if (arg == "--layout") {
            const char* v = need_val(arg);
            if (!v) return false;
            std::string l = v;
            if (l == "soa") cfg.layout = LayoutKind::SoA;
            else if (l == "aos") cfg.layout = LayoutKind::AoS;
            else {
                std::cerr << "Error: unknown --layout '" << l << "'\n";
                return false;
            }
        } else if (arg == "--mode") {
            const char* v = need_val(arg);
            if (!v) return false;
            std::string m = v;
            if (m == "all") cfg.mode = RunMode::All;
            else if (m == "scan") cfg.mode = RunMode::ScanOnly;
            else if (m == "benchmark") cfg.mode = RunMode::BenchmarkOnly;
            else if (m == "roofline") cfg.mode = RunMode::Roofline;
            else {
                std::cerr << "Error: unknown --mode '" << m << "'\n";
                return false;
            }
        } else if (arg == "--cold-only") {
            cfg.run_cold = true;
            cfg.run_hot = false;
        } else if (arg == "--hot-only") {
            cfg.run_cold = false;
            cfg.run_hot = true;
        } else if (arg == "--save-timeseries") {
            cfg.save_timeseries = true;
        } else if (arg == "--bench-ls") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.bench_ls = std::stoi(v);
        } else if (arg == "--bench-sweeps") {
            const char* v = need_val(arg);
            if (!v) return false;
            cfg.bench_sweeps = std::stoi(v);
        } else {
            std::cerr << "Error: unknown option '" << arg << "'\n";
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

}  // namespace su2
