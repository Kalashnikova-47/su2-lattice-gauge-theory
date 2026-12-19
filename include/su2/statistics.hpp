#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace su2 {

struct Res {
    double mean;
    double err;
};

// Binned jackknife for a linear observable.
// N measurements -> Nb = N / B bins of size B.
inline Res jackknife(const std::vector<double>& data, int B) {
    if (B <= 0) return {0.0, 0.0};
    int N = static_cast<int>(data.size());
    int Nb = N / B;
    if (Nb <= 1) return {0.0, 0.0};

    double total_sum = 0.0;
    std::vector<double> bin_sums(static_cast<std::size_t>(Nb), 0.0);
    for (int i = 0; i < Nb * B; i++) {
        total_sum += data[static_cast<std::size_t>(i)];
        bin_sums[static_cast<std::size_t>(i / B)] += data[static_cast<std::size_t>(i)];
    }
    double mean = total_sum / static_cast<double>(Nb * B);

    double err_sq = 0.0;
    for (int i = 0; i < Nb; i++) {
        double jk_val = (total_sum - bin_sums[static_cast<std::size_t>(i)]) /
                        static_cast<double>((Nb - 1) * B);
        double diff = jk_val - mean;
        err_sq += diff * diff;
    }
    return {mean, std::sqrt(static_cast<double>(Nb - 1) * err_sq / static_cast<double>(Nb))};
}

// Joint jackknife for nonlinear Polyakov loop observables:
//   chi = V_3 * (<L_bar^2> - <|L_bar|>^2)
//   U4  = 1 - <L_bar^4> / (3 * <L_bar^2>^2)
inline void jackknife_derived(const std::vector<double>& Lb,
                              int B,
                              double vol3,
                              Res& L_abs,
                              Res& chi,
                              Res& U4) {
    if (B <= 0) {
        L_abs = chi = U4 = {0.0, 0.0};
        return;
    }
    int N = static_cast<int>(Lb.size());
    int Nb = N / B;
    if (Nb <= 1) {
        L_abs = chi = U4 = {0.0, 0.0};
        return;
    }

    double sum_absL = 0.0, sum_L2 = 0.0, sum_L4 = 0.0;
    std::vector<double> b_absL(static_cast<std::size_t>(Nb), 0.0);
    std::vector<double> b_L2(static_cast<std::size_t>(Nb), 0.0);
    std::vector<double> b_L4(static_cast<std::size_t>(Nb), 0.0);

    for (int i = 0; i < Nb * B; i++) {
        double x = Lb[static_cast<std::size_t>(i)];
        double aL = std::abs(x);
        double L2 = x * x;
        double L4 = L2 * L2;
        sum_absL += aL;
        sum_L2 += L2;
        sum_L4 += L4;
        std::size_t bi = static_cast<std::size_t>(i / B);
        b_absL[bi] += aL;
        b_L2[bi] += L2;
        b_L4[bi] += L4;
    }

    double denom = static_cast<double>(Nb * B);
    double m_absL = sum_absL / denom;
    double m_L2 = sum_L2 / denom;
    double m_L4 = sum_L4 / denom;

    L_abs.mean = m_absL;
    chi.mean = vol3 * (m_L2 - m_absL * m_absL);
    U4.mean = (m_L2 > 1e-16) ? 1.0 - m_L4 / (3.0 * m_L2 * m_L2) : 0.0;

    double sq_absL = 0.0, sq_chi = 0.0, sq_U4 = 0.0;
    double jk_denom = static_cast<double>((Nb - 1) * B);

    for (int i = 0; i < Nb; i++) {
        std::size_t bi = static_cast<std::size_t>(i);
        double jk_absL = (sum_absL - b_absL[bi]) / jk_denom;
        double jk_L2 = (sum_L2 - b_L2[bi]) / jk_denom;
        double jk_L4 = (sum_L4 - b_L4[bi]) / jk_denom;

        double jk_chi = vol3 * (jk_L2 - jk_absL * jk_absL);
        double jk_u4 = (jk_L2 > 1e-16) ? 1.0 - jk_L4 / (3.0 * jk_L2 * jk_L2) : 0.0;

        sq_absL += (jk_absL - L_abs.mean) * (jk_absL - L_abs.mean);
        sq_chi += (jk_chi - chi.mean) * (jk_chi - chi.mean);
        sq_U4 += (jk_u4 - U4.mean) * (jk_u4 - U4.mean);
    }

    double factor = static_cast<double>(Nb - 1) / static_cast<double>(Nb);
    L_abs.err = std::sqrt(factor * sq_absL);
    chi.err = std::sqrt(factor * sq_chi);
    U4.err = std::sqrt(factor * sq_U4);
}

// Madras-Sokal (1988) automatic-windowing integrated autocorrelation time:
//   tau_int(W) = 1/2 + sum_{t=1}^{W} Gamma(t) / Gamma(0),
// truncated at the first lag W >= c * max(0.5, tau_int(W)) (default c = 5.0).
// Convention: independent white noise gives tau_int = 0.5 and N_eff = N / (2 * tau_int) = N.
inline double integrated_autocorr_time(const std::vector<double>& data, double c_window = 5.0) {
    const std::size_t N = data.size();
    if (N < 8) return 0.5;

    double mean = 0.0;
    for (double x : data) mean += x;
    mean /= static_cast<double>(N);

    double gamma0 = 0.0;
    for (double x : data) {
        double d = x - mean;
        gamma0 += d * d;
    }
    gamma0 /= static_cast<double>(N);
    if (gamma0 <= 1e-30) return 0.5;

    double tau = 0.5;
    const std::size_t max_lag = N / 4;
    for (std::size_t t = 1; t <= max_lag; t++) {
        double cov = 0.0;
        for (std::size_t i = 0; i + t < N; i++) {
            cov += (data[i] - mean) * (data[i + t] - mean);
        }
        cov /= static_cast<double>(N);
        tau += cov / gamma0;

        if (static_cast<double>(t) >= c_window * std::max(0.5, tau)) {
            break;
        }
    }
    return std::max(0.1, tau);
}

inline double effective_sample_size(std::size_t n_samples, double tau_int) {
    return static_cast<double>(n_samples) / std::max(1.0, 2.0 * tau_int);
}

}  // namespace su2
