#pragma once

#include "rates.hpp"
#include "protein_parameters.hpp"

namespace phylo {

template<int K>
struct ModelFit {
    Mat<K> exchange;
    double alpha;
    double scale;
    double gain;
};

template<int K, int R>
double mixture_likelihood(const FixedRateScorer<K>& scorer, const Patterns& patterns,
                          const std::vector<int>& sample, double alpha, double scale) {
    const auto categories = gamma_rates<R>(alpha);
    std::vector<double> rates(categories.begin(), categories.end());
    for (double& r : rates) r *= scale;
    const auto logs = scorer.score(rates, sample);
    double score = 0;
    const size_t columns = sample.size();
    for (size_t s = 0; s < columns; ++s) {
        double best = logs[s];
        for (int r = 1; r < R; ++r) best = std::max(best, logs[r * columns + s]);
        double intensity = 0;
        for (int r = 0; r < R; ++r) intensity += std::exp(logs[r * columns + s] - best);
        score += patterns.count[sample[s]] * (best + std::log(intensity / R));
    }
    return score;
}

template<int K, int R>
ModelFit<K> fit_model(const Tree& tree, const Patterns& patterns, const Substitution<K>& initial,
                      const Mat<K>& exchange, const TerminalComposition<K>& composition, double alpha) {
    const size_t count = patterns.column.size();
    ModelFit<K> best{exchange, alpha, 1.0, 0.0};
    if (tree.leaves < 8 || count < 65 || std::getenv("RILL_FIXED_MODEL")) return best;

    const size_t minimum = K == 4 ? 40 : 32;
    const size_t maximum = K == 4 ? 540 : 220;
    const size_t cap = K == 4 ? 120000 : 26000;
    const size_t sample_size = std::min(count, std::clamp(cap / tree.leaves, minimum, maximum));
    std::vector<int> sample;
    sample.reserve(sample_size);
    for (size_t s = 0; s < sample_size; ++s) sample.push_back((s * count + count / 2) / sample_size);

    auto score = [&](const Mat<K>& test_exchange, double test_alpha, double test_scale) {
        const Substitution<K> model(initial.pi, test_exchange);
        const FixedRateScorer<K> scorer(tree, patterns, model, composition);
        return mixture_likelihood<K, R>(scorer, patterns, sample, test_alpha, test_scale);
    };
    const bool fixed_alpha = std::getenv("RILL_ALPHA") != nullptr;
    const double starting = score(exchange, alpha, 1);
    double optimum = starting;

    auto accept = [&](const Mat<K>& proposal, double proposal_alpha, double proposal_scale, double penalty) {
        const double candidate = score(proposal, proposal_alpha, proposal_scale) - penalty;
        if (candidate <= optimum + 1e-6) return;
        optimum = candidate;
        best = {proposal, proposal_alpha, proposal_scale, candidate - starting};
    };

    if constexpr (K == 4) {
        constexpr std::array<std::array<int, 2>, 6> pairs{{{0, 2}, {1, 3}, {0, 3}, {1, 2}, {0, 1}, {2, 3}}};
        auto penalty = [&](const Mat<K>& proposal) {
            std::array<double, 6> change{};
            for (size_t i = 0; i < pairs.size(); ++i) {
                const auto [x, y] = pairs[i];
                change[i] = std::log(proposal[x * K + y] / exchange[x * K + y]);
            }
            const double shift = std::accumulate(change.begin(), change.end(), 0.0) / change.size();
            double sum = 0;
            for (const double value : change) sum += (value - shift) * (value - shift);
            return 0.6 * sum;
        };
        const int passes = static_cast<size_t>(tree.leaves) * sample_size <= 165000 ? 2 : 1;
        for (int pass = 0; pass < passes; ++pass) {
            const double step = pass == 0 ? 0.43 : 0.19;
            for (const auto [x, y] : pairs) {
                const auto center = best.exchange;
                for (const double sign : {-1.0, 1.0}) {
                    auto p = center;
                    const double changed = center[x * K + y] * std::exp(sign * step);
                    p[x * K + y] = p[y * K + x] = std::clamp(changed, 0.04, 12.0);
                    accept(p, best.alpha, best.scale, penalty(p));
                }
            }
            if (!fixed_alpha) {
                const auto old = best;
                for (const double direction : {-1.0, 1.0}) {
                    const double a = std::clamp(old.alpha * std::exp(direction * 0.85 * step), 0.14, 40.0);
                    for (double factor : {1.0, std::exp(-direction * 0.19)}) {
                        accept(old.exchange, a, std::clamp(old.scale * factor, 0.55, 1.8), penalty(old.exchange));
                    }
                }
            }
            const auto old = best;
            for (const double sign : {-1.0, 1.0})
                accept(old.exchange, old.alpha, std::clamp(old.scale * std::exp(sign * 0.29 * step), 0.55, 1.8),
                       penalty(old.exchange));
        }
    } else {
        double lg_rate = 0, uniform_rate = 0;
        for (int i = 0; i < K; ++i) {
            for (int j = i + 1; j < K; ++j) {
                const double mass = initial.pi[i] * initial.pi[j];
                lg_rate += mass * exchange[i * K + j];
                uniform_rate += mass;
            }
        }
        const double uniform_exchange = lg_rate / uniform_rate;
        for (const auto& proposal : {protein_exchange(wag_exchange), protein_exchange(jtt_exchange)})
            accept(proposal, alpha, 1, 1.4);
        for (double weight : {0.04, 0.22, 0.54, 0.80, 0.94}) {
            Mat<K> proposal{};
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < i; ++j)
                    proposal[i * K + j] = proposal[j * K + i] =
                        weight * exchange[i * K + j] + (1 - weight) * uniform_exchange;
            accept(proposal, alpha, 1, 1.5 + (1 - weight) * 0.5);
        }
        if (!fixed_alpha) {
            const auto old = best;
            for (double factor : {0.65, 0.84, 1.2, 1.55}) {
                const double a = std::clamp(alpha * factor, 0.14, 35.0);
                accept(old.exchange, a, old.scale, 0);
                const double scale = std::clamp(std::pow(factor, -0.43), 0.6, 1.65);
                accept(old.exchange, a, scale, 0);
            }
        }
    }
    return best;
}

} // namespace phylo
