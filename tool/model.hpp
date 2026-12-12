#pragma once

#include "common.hpp"

namespace phylo {

// Published LG parameter table, with the standard ARNDCQEGHILKMFPSTWYV order.
inline constexpr double lg_exchange[190] = {
    0.425093,
    0.276818, 0.751878,
    0.395144, 0.123954, 5.076149,
    2.489084, 0.534551, 0.528768, 0.062556,
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808,
    1.038545, 0.363970, 0.541712, 5.243870, 0.003499, 4.128591,
    2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847,
    0.358858, 2.426601, 4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484,
    0.149830, 0.126991, 0.191503, 0.010690, 0.320627, 0.072854, 0.044265, 0.008705, 0.108882,
    0.395337, 0.301848, 0.068427, 0.015076, 0.594007, 0.582457, 0.069673, 0.044261, 0.366317, 4.145067,
    0.536518, 6.326067, 2.145078, 0.282959, 0.013266, 3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500,
    1.124035, 0.484133, 0.371004, 0.025548, 0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604,
    0.253701, 0.052722, 0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918, 1.798853,
    1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851, 0.078281, 0.249060, 0.390322, 0.099849, 0.094464,
    4.727182, 0.858151, 4.008358, 1.240275, 2.784478, 1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739, 0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279,
    0.180717, 0.593607, 0.045376, 0.029890, 0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121, 0.095131, 0.248862, 0.140825,
    0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037, 0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841, 3.151815,
    2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013, 10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313
};
inline constexpr double lg_pi[20] = {
    0.079066, 0.055941, 0.041977, 0.053052, 0.012937, 0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
    0.099081, 0.064600, 0.022951, 0.042302, 0.044040, 0.061197, 0.053287, 0.012066, 0.034155, 0.069147
};

template<int K> using Mat = std::array<double, K * K>;

template<int K>
inline void symmetric_eigen(Mat<K>& a, Mat<K>& vectors) {
    vectors.fill(0);
    for (int i = 0; i < K; ++i) vectors[i * K + i] = 1;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double max_off_diagonal = 0;
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                const double off = a[i * K + j];
                max_off_diagonal = std::max(max_off_diagonal, std::abs(off));
                if (std::abs(off) < 1e-14) continue;
                const double delta = (a[j * K + j] - a[i * K + i]) / (2 * off);
                const double t = std::copysign(1.0, delta) /
                                 (std::abs(delta) + std::sqrt(1 + delta * delta));
                const double c = 1 / std::sqrt(1 + t * t);
                const double s = c * t;
                a[i * K + i] -= t * off;
                a[j * K + j] += t * off;
                a[i * K + j] = a[j * K + i] = 0;
                for (int k = 0; k < K; ++k) {
                    if (k != i && k != j) {
                        const double x = a[k * K + i], y = a[k * K + j];
                        a[k * K + i] = a[i * K + k] = c * x - s * y;
                        a[k * K + j] = a[j * K + k] = s * x + c * y;
                    }
                    const double x = vectors[k * K + i], y = vectors[k * K + j];
                    vectors[k * K + i] = c * x - s * y;
                    vectors[k * K + j] = s * x + c * y;
                }
            }
        }
        if (max_off_diagonal < 1e-13) break;
    }
}

inline double gamma_cdf(double a, double x) {
    if (x <= 0) return 0;
    const double factor = std::exp(a * std::log(x) - x - std::lgamma(a));
    if (x < a + 1) {
        double term = 1 / a, sum = term;
        for (int k = 1; k < 200; ++k) {
            term *= x / (a + k);
            sum += term;
            if (term < 1e-13 * sum) break;
        }
        return factor * sum;
    }
    double b = x + 1 - a, c = 1e100, d = 1 / b, h = d;
    for (int k = 1; k < 200; ++k) {
        const double p = k * (a - k);
        b += 2;
        d = 1 / std::max(1e-100, p * d + b);
        c = std::max(1e-100, b + p / c);
        const double change = c * d;
        h *= change;
        if (std::abs(change - 1) < 1e-13) break;
    }
    return std::clamp(1 - factor * h, 0.0, 1.0);
}

template<int R> inline std::array<double, R> gamma_rates(double alpha) {
    std::array<double, R> rates{};
    double cdf = 0;
    for (int k = 0; k < R - 1; ++k) {
        double lo = 0, hi = std::max(4.0, 2 * alpha);
        const double p = static_cast<double>(k + 1) / R;
        while (gamma_cdf(alpha, hi) < p) hi *= 2;
        for (int j = 0; j < 55; ++j) {
            const double mid = (lo + hi) * 0.5;
            if (gamma_cdf(alpha, mid) < p) lo = mid;
            else hi = mid;
        }
        const double next_cdf = gamma_cdf(alpha + 1, (lo + hi) * 0.5);
        rates[k] = R * (next_cdf - cdf);
        cdf = next_cdf;
    }
    rates[R - 1] = R * (1 - cdf);
    return rates;
}

template<int K>
struct Substitution {
    std::array<double, K> pi;
    std::array<double, K> lambda;
    Mat<K> eigen;
    std::array<float, K * K> basis;

    Substitution(const std::array<double, K>& frequencies, const Mat<K>& exchange) : pi(frequencies) {
        Mat<K> a{};
        double rate = 0;
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                if (i == j) continue;
                a[i * K + i] -= exchange[i * K + j] * pi[j];
                a[i * K + j] = exchange[i * K + j] * std::sqrt(pi[i] * pi[j]);
            }
            rate -= pi[i] * a[i * K + i];
        }
        for (double& x : a) x /= rate;
        symmetric_eigen<K>(a, eigen);
        for (int i = 0; i < K; ++i) {
            lambda[i] = std::min(0.0, a[i * K + i]);
            for (int k = 0; k < K; ++k)
                basis[i * K + k] = static_cast<float>(eigen[i * K + k] * std::sqrt(pi[i]));
        }
    }

    // Rows are observed states and columns are the states before the edge.
    void transition(double t, float* matrix) const {
        std::array<double, K> exp{};
        for (int k = 0; k < K; ++k) exp[k] = std::exp(t * lambda[k]);
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j <= i; ++j) {
                double p = 0;
                for (int k = 0; k < K; ++k) p += eigen[i * K + k] * eigen[j * K + k] * exp[k];
                const double frequency_ratio = std::sqrt(pi[i] / pi[j]);
                matrix[i * K + j] = static_cast<float>(std::max(0.0, p * frequency_ratio));
                matrix[j * K + i] = static_cast<float>(std::max(0.0, p / frequency_ratio));
            }
        }
    }
};

template<int K>
inline std::array<double, K> alignment_frequencies(const Alignment& msa) {
    std::array<double, K> pi{};
    for (int c = 0; c < K; ++c) {
        if constexpr (K == 20) pi[c] = 30.0 * lg_pi[c];
        else pi[c] = 4;
    }
    for (const auto& row : msa.state)
        for (const uint8_t c : row)
            if (c < K) ++pi[c];
    const double count = std::accumulate(pi.begin(), pi.end(), 0.0);
    for (int c = 0; c < K; ++c) {
        pi[c] /= count;
        if constexpr (K == 20) pi[c] = 0.85 * pi[c] + 0.15 * lg_pi[c];
    }
    const double sum = std::accumulate(pi.begin(), pi.end(), 0.0);
    for (double& p : pi) p /= sum;
    return pi;
}

inline Mat<20> protein_exchange(const double (&table)[190] = lg_exchange) {
    Mat<20> rates{};
    unsigned p = 0;
    for (int i = 1; i < 20; ++i)
        for (int j = 0; j < i; ++j)
            rates[i * 20 + j] = rates[j * 20 + i] = table[p++];
    return rates;
}

} // namespace phylo
