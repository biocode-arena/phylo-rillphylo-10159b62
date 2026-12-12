#pragma once

#include "model.hpp"

namespace phylo {

template<int K>
struct TerminalComposition {
    std::vector<int> offset;
    std::vector<std::array<float, K * K>> emission;
    double excess = 0;

    const float* row(int taxon, int observed) const {
        const int id = offset[taxon];
        return id < 0 ? nullptr : emission[id].data() + observed * K;
    }
};

template<int K>
TerminalComposition<K> fit_composition(const Alignment& msa, const std::array<double, K>& pi,
                                      const Mat<K>& exchange) {
    const int n = static_cast<int>(msa.state.size());
    TerminalComposition<K> result;
    result.offset.assign(n, -1);
    if (n < 8 || msa.sites < 80 || std::getenv("RILL_STATIONARY")) return result;
    std::vector<std::array<float, K>> by_site(msa.sites);
    #pragma omp parallel for schedule(static) if(static_cast<size_t>(n) * msa.sites >= 500000)
    for (int s = 0; s < msa.sites; ++s) {
        std::array<int, K> counts{};
        int known = 0;
        for (const auto& row : msa.state) {
            const uint8_t c = row[s];
            if (c < K) {
                ++counts[c];
                ++known;
            }
        }
        for (int c = 0; c < K; ++c) by_site[s][c] = (counts[c] + 5 * pi[c]) / (known + 5);
    }

    std::vector<std::array<double, K>> target(n);
    std::vector<double> deviation(n);
    std::vector<int> observed(n);
    #pragma omp parallel for schedule(static) if(static_cast<size_t>(n) * msa.sites >= 500000)
    for (int i = 0; i < n; ++i) {
        std::array<double, K> residual{};
        std::array<double, K> variance{};
        int known = 0;
        for (int s = 0; s < msa.sites; ++s) {
            const uint8_t c = msa.state[i][s];
            if (c >= K) continue;
            ++known;
            residual[c] += 1;
            for (int k = 0; k < K; ++k) {
                const double p = by_site[s][k];
                residual[k] -= p;
                variance[k] += p * (1 - p);
            }
        }
        if (known < 30) continue;
        observed[i] = known;
        double score = 0;
        for (int c = 0; c < K; ++c) {
            target[i][c] = residual[c] / known;
            score += residual[c] * residual[c] / (variance[c] + 0.5);
        }
        deviation[i] = score / K;
    }

    std::vector<double> valid;
    valid.reserve(n);
    for (int i = 0; i < n; ++i)
        if (observed[i] >= 30) valid.push_back(deviation[i]);
    if (valid.size() < 8) return result;
    const auto center = valid.begin() + valid.size() / 2;
    std::nth_element(valid.begin(), center, valid.end());
    result.excess = *center;
    const double strength = std::clamp((*center - 1.20) / 1.35, 0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        if (deviation[i] <= 1.4) continue;
        const double taxon_strength = std::max(strength, std::clamp((deviation[i] - 4.0) / 5.0, 0.0, 0.9));
        const double shrink = taxon_strength * (1 - 1.0 / deviation[i]) *
                              observed[i] / (observed[i] + 6.0 * K);
        if (shrink < 0.03) continue;

        std::array<double, K> adjusted;
        for (int c = 0; c < K; ++c) adjusted[c] = std::max(0.08 * pi[c], pi[c] + shrink * target[i][c]);
        const double sum = std::accumulate(adjusted.begin(), adjusted.end(), 0.0);
        std::array<double, K> surplus{}, deficit{};
        std::array<float, K * K> channel{};
        double moved = 0;
        for (int c = 0; c < K; ++c) {
            adjusted[c] /= sum;
            deficit[c] = std::max(0.0, pi[c] - adjusted[c]);
            surplus[c] = std::max(0.0, adjusted[c] - pi[c]);
            channel[c * K + c] = static_cast<float>(1 - deficit[c] / pi[c]);
            moved += deficit[c];
        }
        if (moved < 0.007) continue;

        // Allocate the marginal shifts preferentially across plausible substitutions.
        std::array<double, K> normalizer{};
        for (int c = 0; c < K; ++c)
            for (int k = 0; k < K; ++k)
                normalizer[c] += surplus[k] * std::sqrt(exchange[c * K + k] + 0.04);
        std::array<double, K * K> flow{};
        for (int c = 0; c < K; ++c) {
            if (deficit[c] == 0 || normalizer[c] == 0) continue;
            for (int k = 0; k < K; ++k)
                flow[k * K + c] = deficit[c] * surplus[k] *
                                  std::sqrt(exchange[c * K + k] + 0.04) / normalizer[c];
        }

        for (int round = 0; round < 14; ++round) {
            for (int k = 0; k < K; ++k) {
                if (surplus[k] == 0) continue;
                double total = std::accumulate(flow.begin() + k * K, flow.begin() + (k + 1) * K, 0.0);
                if (total <= 0) continue;
                for (int c = 0; c < K; ++c) flow[k * K + c] *= surplus[k] / total;
            }
            for (int c = 0; c < K; ++c) {
                if (deficit[c] == 0) continue;
                double total = 0;
                for (int k = 0; k < K; ++k) total += flow[k * K + c];
                if (total <= 0) continue;
                for (int k = 0; k < K; ++k) flow[k * K + c] *= deficit[c] / total;
            }
        }
        for (int k = 0; k < K; ++k)
            for (int c = 0; c < K; ++c) channel[k * K + c] += static_cast<float>(flow[k * K + c] / pi[c]);
        result.offset[i] = static_cast<int>(result.emission.size());
        result.emission.push_back(channel);
    }
    return result;
}

} // namespace phylo
