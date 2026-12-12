#pragma once

#include "model.hpp"
#if defined(__AVX2__) || defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace phylo {

inline constexpr std::array<uint8_t, 20> dayhoff_bin{
    1, 3, 2, 2, 0, 2, 2, 1, 3, 4, 4, 3, 4, 5, 1, 1, 1, 5, 5, 4
};

struct LocusStats {
    static constexpr int curve_size = 260;
    std::array<double, 20> pi{};
    std::vector<std::array<float, 20>> composition;
    std::vector<std::array<float, 6>> reduced_composition;
    std::array<float, curve_size> full_inverse{};
    std::array<float, curve_size> reduced_inverse{};
    std::vector<uint8_t> recoded;
    std::vector<uint64_t> dna_masks;
    int words = 0;
    double mismatch_limit = 0;
    double reduced_limit = 0;
    double disparity = 0;
    double scale = 1;
};

inline std::array<float, LocusStats::curve_size> lg_correction(const Substitution<20>& model, bool reduced) {
    std::array<double, 20> amplitude{};
    for (int k = 0; k < 20; ++k) {
        std::array<double, 20> groups{};
        for (int c = 0; c < 20; ++c) {
            groups[reduced ? dayhoff_bin[c] : c] += std::sqrt(model.pi[c]) * model.eigen[c * 20 + k];
        }
        amplitude[k] = std::inner_product(groups.begin(), groups.end(), groups.begin(), 0.0);
    }
    double limit = 0;
    for (int k = 0; k < 20; ++k) if (model.lambda[k] < -1e-10) limit += amplitude[k];
    const double alpha = 2.8;
    auto mismatch = [&](double t) {
        double value = 0;
        for (int k = 0; k < 20; ++k)
            value += amplitude[k] * (1 - std::pow(1 - model.lambda[k] * t / alpha, -alpha));
        return value / limit;
    };
    std::array<float, LocusStats::curve_size> result{};
    const double saturation = 0.875;
    const double max_distance = 6.5;
    for (int i = 1; i < LocusStats::curve_size; ++i) {
        const double p = std::min(saturation, i / 240.0);
        double lo = result[i - 1], hi = max_distance;
        lo = std::min(lo, hi);
        for (int j = 0; j < 21; ++j) {
            const double mid = (lo + hi) * 0.5;
            if (mismatch(mid) < p) lo = mid;
            else hi = mid;
        }
        result[i] = (lo + hi) * 0.5;
        if (i / 240.0 > saturation)
            result[i] = result[i - 1] + std::min(0.08f, result[210] - result[209]);
    }
    return result;
}

inline LocusStats locus_stats(const Alignment& msa, const Locus& locus) {
    LocusStats stats;
    const size_t n = msa.names.size();
    const int length = locus.end - locus.begin;
    stats.composition.resize(n);
    const int alphabet = msa.alphabet;
    std::vector<int> known(n);
    stats.pi.fill(0.5);
    for (size_t i = 0; i < n; ++i) {
        auto& profile = stats.composition[i];
        for (int s = locus.begin; s < locus.end; ++s) {
            const int c = msa.state[i][s];
            if (c < alphabet) {
                ++profile[c];
                ++stats.pi[c];
                ++known[i];
            }
        }
    }
    const double count = std::accumulate(stats.pi.begin(), stats.pi.begin() + alphabet, 0.0);
    for (int c = 0; c < alphabet; ++c) stats.pi[c] /= count;

    std::vector<double> deviations;
    deviations.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        auto& profile = stats.composition[i];
        double metric = 0;
        for (int c = 0; c < alphabet; ++c) {
            const double target = known[i] * stats.pi[c];
            const double diff = profile[c] - target;
            metric += diff * diff / (target + 0.5);
            profile[c] = (profile[c] + 6 * stats.pi[c]) / (known[i] + 6.0);
        }
        if (known[i] >= 42) deviations.push_back(metric / (alphabet - 1));
    }
    if (deviations.size() >= 8) {
        const auto point = deviations.begin() + (deviations.size() * 4) / 5;
        std::nth_element(deviations.begin(), point, deviations.end());
        stats.disparity = *point;
    }

    stats.mismatch_limit = 1.0 - std::inner_product(stats.pi.begin(), stats.pi.begin() + alphabet,
                                                    stats.pi.begin(), 0.0);
    if (alphabet == 4 && stats.disparity >= 2.25 && length >= 80) {
        stats.words = (length + 63) / 64;
        stats.dna_masks.assign(n * 4 * stats.words, 0);
        #pragma omp parallel for schedule(static) if(n * length >= 200000)
        for (size_t i = 0; i < n; ++i) {
            auto* dest = stats.dna_masks.data() + i * 4 * stats.words;
            for (int s = 0; s < length; ++s) {
                const int x = msa.state[i][locus.begin + s];
                if (x < 4) dest[x * stats.words + s / 64] |= UINT64_C(1) << (s % 64);
            }
        }
    }
    if (alphabet == 20) {
        stats.reduced_composition.resize(n);
        std::array<double, 6> marginal{};
        std::array<double, 20> pi = stats.pi;
        for (int c = 0; c < 20; ++c) {
            marginal[dayhoff_bin[c]] += pi[c];
            pi[c] = 0.85 * pi[c] + 0.15 * lg_pi[c];
        }
        const double units = std::accumulate(pi.begin(), pi.end(), 0.0);
        for (double& c : pi) c /= units;
        const Substitution<20> model(pi, protein_exchange());
        stats.full_inverse = lg_correction(model, false);
        stats.reduced_inverse = lg_correction(model, true);
        stats.reduced_limit = 1 - std::inner_product(marginal.begin(), marginal.end(), marginal.begin(), 0.0);
        stats.recoded.resize(n * length);
        #pragma omp parallel for schedule(static) if(n * length >= 200000)
        for (size_t i = 0; i < n; ++i) {
            for (int c = 0; c < 20; ++c)
                stats.reduced_composition[i][dayhoff_bin[c]] += stats.composition[i][c];
            for (int s = 0; s < length; ++s) {
                const int c = msa.state[i][locus.begin + s];
                stats.recoded[i * length + s] = c < 20 ? dayhoff_bin[c] : 255;
            }
        }
    }
    return stats;
}

struct PairEstimate {
    double distance;
    double variance;
};

inline double corrected_distance(double fraction, double limit, double alpha) {
    const double z = std::clamp(fraction / limit, 0.0, 1.1);
    constexpr double cap = 0.88;
    const double x = std::min(z, cap);
    const double time = alpha * std::expm1(-std::log1p(-x) / alpha);
    constexpr double slope = 14.158590242424816; // pow(1 - 0.88, -1.25)
    return limit * (time + std::max(0.0, z - cap) * (alpha == 4 ? slope : std::pow(1 - cap, -1.0 / alpha - 1)));
}

struct PairCounts {
    int overlap = 0;
    int same = 0;
    int recoded_same = 0;
};

inline PairCounts count_matches(const uint8_t* x, const uint8_t* y,
                                const uint8_t* xr, const uint8_t* yr, int length) {
    PairCounts count;
    int s = 0;
#if defined(__AVX512BW__)
    const __m512i gap = _mm512_set1_epi8(-1);
    for (; s + 64 <= length; s += 64) {
        const __m512i a = _mm512_loadu_si512(x + s);
        const __m512i b = _mm512_loadu_si512(y + s);
        const uint64_t seen = _mm512_cmpneq_epi8_mask(a, gap) & _mm512_cmpneq_epi8_mask(b, gap);
        count.overlap += __builtin_popcountll(seen);
        count.same += __builtin_popcountll(seen & _mm512_cmpeq_epi8_mask(a, b));
        if (xr) {
            const __m512i c = _mm512_loadu_si512(xr + s);
            const __m512i d = _mm512_loadu_si512(yr + s);
            count.recoded_same += __builtin_popcountll(seen & _mm512_cmpeq_epi8_mask(c, d));
        }
    }
#elif defined(__AVX2__)
    const __m256i gap = _mm256_set1_epi8(-1);
    for (; s + 32 <= length; s += 32) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + s));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + s));
        const unsigned seen = ~static_cast<unsigned>(_mm256_movemask_epi8(
            _mm256_or_si256(_mm256_cmpeq_epi8(a, gap), _mm256_cmpeq_epi8(b, gap))));
        count.overlap += __builtin_popcount(seen);
        count.same += __builtin_popcount(seen & static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b))));
        if (xr) {
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + s));
            const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(yr + s));
            count.recoded_same += __builtin_popcount(seen & static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(c, d))));
        }
    }
#endif
    for (; s < length; ++s) {
        const bool observed = x[s] != 255 && y[s] != 255;
        count.overlap += observed;
        count.same += observed && x[s] == y[s];
        if (xr) count.recoded_same += observed && xr[s] == yr[s];
    }
    return count;
}

inline std::array<int, 16> dna_joint(const LocusStats& stats, size_t a, size_t b) {
    const auto* x = stats.dna_masks.data() + a * 4 * stats.words;
    const auto* y = stats.dna_masks.data() + b * 4 * stats.words;
    std::array<int, 16> f{};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int count = 0;
            const auto* xi = x + i * stats.words;
            const auto* yj = y + j * stats.words;
            #pragma omp simd reduction(+:count)
            for (int w = 0; w < stats.words; ++w) count += __builtin_popcountll(xi[w] & yj[w]);
            f[i * 4 + j] = count;
        }
    }
    return f;
}

inline double paralinear(const std::array<int, 16>& frequencies, double cover,
                         const std::array<double, 4>& a, const std::array<double, 4>& b,
                         double correlation, double fallback, double strength) {
    if (cover < 65 || correlation < 0.03) return fallback;
    std::array<double, 16> table;
    std::array<double, 4> left{}, right{};
    double moved = 0;
    for (int i = 0; i < 4; ++i) {
        left[i] = std::max(0.0, a[i] - b[i]);
        right[i] = std::max(0.0, b[i] - a[i]);
        moved += left[i];
    }
    const double c = std::clamp(correlation, 0.0, 1.0);
    const double fraction = std::clamp(16.0 / cover, 0.035, 0.20);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const double coupling = (i == j ? std::min(a[i], b[j]) : 0.0) +
                                    (moved > 0 ? left[i] * right[j] / moved : 0.0);
            const double prior = (1 - c) * a[i] * b[j] + c * coupling;
            const double value = (1 - fraction) * (frequencies[i * 4 + j] + a[i] * b[j]) / (cover + 1) +
                                 fraction * prior;
            table[i * 4 + j] = value / std::sqrt(a[i] * b[j]);
        }
    }
    double determinant = 1;
    double min_pivot = 1;
    for (int i = 0; i < 4; ++i) {
        int best = i;
        for (int j = i + 1; j < 4; ++j)
            if (std::abs(table[j * 4 + i]) > std::abs(table[best * 4 + i])) best = j;
        if (best != i) {
            for (int j = i; j < 4; ++j) std::swap(table[i * 4 + j], table[best * 4 + j]);
            determinant = -determinant;
        }
        const double pivot = table[i * 4 + i];
        min_pivot = std::min(min_pivot, std::abs(pivot));
        if (min_pivot < 0.012) return fallback;
        determinant *= pivot;
        for (int j = i + 1; j < 4; ++j) {
            const double ratio = table[j * 4 + i] / pivot;
            for (int k = i + 1; k < 4; ++k) table[j * 4 + k] -= ratio * table[i * 4 + k];
        }
    }
    if (determinant <= 0.00005 || determinant > 1.02) return fallback;
    const double time = 3.0 * std::expm1(-std::log(std::min(1.0, determinant)) / 12.0);
    const double weight = strength * std::clamp(min_pivot * std::sqrt(cover) * 0.28, 0.0, 1.0);
    return fallback + weight * (std::clamp(time, 0.52 * fallback, 2.0 * fallback + 0.02) - fallback);
}

inline double lookup(const std::array<float, LocusStats::curve_size>& curve, double p) {
    const double x = std::clamp(240 * p, 0.0, static_cast<double>(curve.size() - 2));
    const int bin = static_cast<int>(x);
    return curve[bin] + (x - bin) * (curve[bin + 1] - curve[bin]);
}

inline PairEstimate pair_distance(const Alignment& msa, const Locus& locus, const LocusStats& stats,
                                  size_t a, size_t b) {
    const int length = locus.end - locus.begin;
    const auto* xr = msa.alphabet == 20 ? stats.recoded.data() + a * length : nullptr;
    const auto* yr = msa.alphabet == 20 ? stats.recoded.data() + b * length : nullptr;
    const auto obs = count_matches(msa.state[a].data() + locus.begin, msa.state[b].data() + locus.begin,
                                   xr, yr, length);
    if (obs.overlap == 0) return {0, 0};
    const double p = static_cast<double>(obs.overlap - obs.same) / obs.overlap;
    double same_at_equilibrium = 0;
    for (int c = 0; c < msa.alphabet; ++c)
        same_at_equilibrium += stats.composition[a][c] * stats.composition[b][c];
    double empirical_limit = 1 - same_at_equilibrium;
    double d = 0;
    if (msa.alphabet == 4) {
        if (stats.words > 0 && obs.overlap >= 65) {
            const auto joint = dna_joint(stats, a, b);
            std::array<double, 4> marginal_a{}, marginal_b{};
            double equilibrium = 0, maximum_match = 0;
            for (int i = 0; i < 4; ++i) {
                marginal_a[i] = 2 * stats.pi[i];
                marginal_b[i] = 2 * stats.pi[i];
                for (int j = 0; j < 4; ++j) {
                    marginal_a[i] += joint[i * 4 + j];
                    marginal_b[i] += joint[j * 4 + i];
                }
                marginal_a[i] /= obs.overlap + 2;
                marginal_b[i] /= obs.overlap + 2;
                equilibrium += marginal_a[i] * marginal_b[i];
                maximum_match += std::min(marginal_a[i], marginal_b[i]);
            }
            empirical_limit = 1 - equilibrium;
            const double strength = std::clamp((stats.disparity - 1.8) * 0.15, 0.0, 0.68);
            const double limit = std::clamp((0.25 - 0.17 * strength) * stats.mismatch_limit +
                                            (0.75 + 0.17 * strength) * empirical_limit, 0.15, 0.99);
            d = corrected_distance(p, limit, 4.0);
            const double correlation = (1 - p - equilibrium) / std::max(0.015, maximum_match - equilibrium);
            d = paralinear(joint, obs.overlap, marginal_a, marginal_b, correlation, d, strength);
        } else {
            const double limit = std::clamp(0.3 * stats.mismatch_limit + 0.7 * empirical_limit, 0.15, 0.99);
            d = corrected_distance(p, limit, 4.0);
        }
    } else {
        const double limit = std::clamp(0.22 * stats.mismatch_limit + 0.78 * empirical_limit, 0.15, 0.99);
        const double reduced_eq = std::inner_product(stats.reduced_composition[a].begin(),
            stats.reduced_composition[a].end(), stats.reduced_composition[b].begin(), 0.0);
        const double reduced_limit = std::clamp(0.22 * stats.reduced_limit + 0.78 * (1 - reduced_eq), 0.12, 0.98);
        const double q = static_cast<double>(obs.overlap - obs.recoded_same) / obs.overlap;
        const double simple = corrected_distance(p, limit, 2.4);
        const double aa = lookup(stats.full_inverse, p / limit);
        const double recoded = lookup(stats.reduced_inverse, q / reduced_limit);
        const double informative = std::clamp(0.42 - 0.16 * p - 0.04 * stats.disparity, 0.10, 0.30);
        d = 0.2 * simple + 0.8 * ((1 - informative) * aa + informative *
                                 std::clamp(recoded, 0.40 * aa, 2.0 * aa + 0.002));
    }
    const double minimum_coverage = std::min(24.0, length * 0.2);
    const double weight = obs.overlap / (obs.overlap + minimum_coverage);
    const double variance = (0.015 + d) / (weight * weight) * static_cast<double>(length) / obs.overlap;
    return {d, variance};
}

inline void complete_pairs(PairMatrices& matrix, double fallback) {
    const int n = static_cast<int>(matrix.size);
    std::vector<double> mean(n);
    std::vector<int> coverage(n);
    bool missing = false;
    for (int a = 0; a < n; ++a) {
        double sum = 0;
        for (int b = 0; b < n; ++b) {
            if (a == b) continue;
            const float d = matrix.d(a)[b];
            if (d < 0) {
                missing = true;
                continue;
            }
            sum += d;
            ++coverage[a];
        }
        mean[a] = coverage[a] > 0 ? sum / coverage[a] : fallback;
    }
    if (!missing) return;
    std::vector<int> anchors(n);
    std::iota(anchors.begin(), anchors.end(), 0);
    const int max_anchors = std::min(n, 32);
    std::partial_sort(anchors.begin(), anchors.begin() + max_anchors, anchors.end(),
                      [&](int a, int b) { return coverage[a] > coverage[b]; });
    anchors.resize(max_anchors);
    std::vector<std::vector<float>> snapshot;
    snapshot.reserve(anchors.size());
    for (int a : anchors) snapshot.emplace_back(matrix.d(a), matrix.d(a) + n);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < a; ++b) {
            if (matrix.d(a)[b] >= 0) continue;
            double nearest = 3 * (fallback + 0.1);
            double lower = 0;
            int shared = 0;
            for (size_t k = 0; k < anchors.size(); ++k) {
                const double da = snapshot[k][a], db = snapshot[k][b];
                if (da < 0 || db < 0) continue;
                const double terminal = std::clamp(mean[anchors[k]] - 0.55 * fallback, 0.0, fallback);
                nearest = std::min(nearest, da + db - terminal);
                lower = std::max(lower, std::abs(da - db));
                ++shared;
            }
            double estimate = std::max(0.03, mean[a] + mean[b] - fallback);
            if (shared)
                estimate = std::clamp(0.35 * estimate + 0.65 * nearest, 0.75 * lower,
                                      std::max(0.75 * lower, nearest + 0.2 * fallback));
            matrix.d(a)[b] = matrix.d(b)[a] = estimate;
            matrix.v(a)[b] = matrix.v(b)[a] = 10 * (0.1 + fallback);
        }
    }
}

inline PairMatrices compute_distances(Alignment& msa) {
    const int n = static_cast<int>(msa.names.size());
    PairMatrices matrix(n);
    std::vector<LocusStats> stats;
    stats.reserve(msa.loci.size());
    for (const auto& locus : msa.loci) stats.push_back(locus_stats(msa, locus));
    if (stats.size() > 1 && n > 1) {
        for (size_t k = 0; k < stats.size(); ++k) {
            std::vector<double> sampled;
            uint64_t seed = 593791;
            for (int trial = 0; trial < 192; ++trial) {
                seed = seed * UINT64_C(6364136223846793005) + 1;
                const size_t a = (seed >> 24) % n;
                seed = seed * UINT64_C(6364136223846793005) + 1;
                const size_t b = (seed >> 24) % n;
                if (a == b) continue;
                const auto p = pair_distance(msa, msa.loci[k], stats[k], a, b);
                if (p.variance > 0) sampled.push_back(p.distance);
            }
            if (!sampled.empty()) {
                const auto mid = sampled.begin() + sampled.size() / 2;
                std::nth_element(sampled.begin(), mid, sampled.end());
                stats[k].scale = std::clamp(*mid, 0.05, 6.0);
            }
        }
    }

    if (msa.loci.size() > 1) {
        double mean_log = 0;
        for (const auto& st : stats) mean_log += std::log(st.scale);
        msa.distance_scale = std::exp(mean_log / stats.size());
    }
    for (size_t k = 0; k < stats.size(); ++k) {
        msa.loci[k].relative_rate = std::clamp(stats[k].scale / msa.distance_scale, 0.39, 2.6);
        msa.loci[k].frequencies = stats[k].pi;
    }

    double total = 0;
    uint64_t known = 0;
    #pragma omp parallel for schedule(dynamic, 4) reduction(+:total, known)
    for (int a = 0; a < n; ++a) {
        for (int b = 0; b < a; ++b) {
            double distance = 0, variance = 0, weight = 0;
            for (size_t k = 0; k < stats.size(); ++k) {
                const auto p = pair_distance(msa, msa.loci[k], stats[k], a, b);
                if (p.variance == 0) continue;
                const double scale = stats[k].scale;
                const double locus_weight = std::sqrt((0.015 + p.distance) / p.variance);
                distance += locus_weight * p.distance / scale;
                variance += locus_weight * locus_weight * p.variance / scale;
                weight += locus_weight;
            }
            if (weight > 0) {
                distance /= weight;
                variance /= weight * weight;
                total += distance;
                ++known;
            }
            matrix.d(a)[b] = matrix.d(b)[a] = weight > 0 ? distance : -1;
            matrix.v(a)[b] = matrix.v(b)[a] = variance;
        }
    }

    if (known < static_cast<uint64_t>(n) * (n - 1) / 2)
        complete_pairs(matrix, known > 0 ? total / known : 1);
    return matrix;
}

} // namespace phylo
