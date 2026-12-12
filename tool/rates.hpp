#pragma once

#include "composition.hpp"
#include "patterns.hpp"

namespace phylo {

template<int K>
inline void apply_matrix(const float* x, const float* matrix, float* y) {
    for (int j = 0; j < K; ++j) y[j] = x[0] * matrix[j];
    for (int i = 1; i < K; ++i) {
        const float weight = x[i];
        const float* row = matrix + i * K;
        #pragma omp simd
        for (int j = 0; j < K; ++j) y[j] += weight * row[j];
    }
}

struct RateFit {
    double alpha;
    double scale;
};

template<int K>
class FixedRateScorer {
    static constexpr int stride = (K + 1) * K;
    const Tree& tree;
    const Patterns& patterns;
    const Substitution<K>& model;
    const TerminalComposition<K>& composition;
    int root;
    std::vector<int> parent, order;

public:
    FixedRateScorer(const Tree& tree, const Patterns& patterns, const Substitution<K>& model,
                    const TerminalComposition<K>& composition)
        : tree(tree), patterns(patterns), model(model), composition(composition),
          root(static_cast<int>(tree.nodes.size()) - 1), order(tree_order(tree, root, parent)) {}

    std::vector<double> score(const std::vector<double>& rates, const std::vector<int>& sites) const {
        const int n = tree.leaves;
        const int count = static_cast<int>(tree.nodes.size());
        const size_t site_count = patterns.column.size();
        const int grid = static_cast<int>(rates.size());
        const size_t rate_stride = static_cast<size_t>(count - 1) * stride;
        std::vector<float> matrices(static_cast<size_t>(grid) * rate_stride);
        #pragma omp parallel for collapse(2) schedule(static) if(static_cast<size_t>(count) * grid >= 800)
        for (int r = 0; r < grid; ++r) {
            for (int v = 0; v < count - 1; ++v) {
                auto* transition = matrices.data() + r * rate_stride + static_cast<size_t>(v) * stride;
                const double length = std::clamp(static_cast<double>(tree.nodes[v].length[tree.slot(v, parent[v])]),
                                                 0.0001, 8.0);
                model.transition(length * rates[r], transition);
                std::fill(transition + K * K, transition + stride, 1);
                if (v >= n) continue;
                const float* channel = composition.row(v, 0);
                if (!channel) continue;
                std::array<float, K * K> copy;
                std::copy(transition, transition + K * K, copy.begin());
                for (int c = 0; c < K; ++c)
                    apply_matrix<K>(channel + c * K, copy.data(), transition + c * K);
            }
        }

        struct Task {
            int node;
            int a, b, c;
        };
        std::vector<Task> tasks;
        tasks.reserve(n - 2);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const int v = *it;
            if (v < n) continue;
            std::array<int, 3> kids{-1, -1, -1};
            int used = 0;
            for (int k = 0; k < tree.nodes[v].degree; ++k) {
                const int u = tree.nodes[v].neighbor[k];
                if (u != parent[v]) kids[used++] = u;
            }
            tasks.push_back({v, kids[0], kids[1], kids[2]});
        }
        std::vector<double> result(static_cast<size_t>(grid) * sites.size());
        const size_t work = static_cast<size_t>(grid) * n * sites.size() * K;
        #pragma omp parallel if(work >= 160000)
        {
            std::vector<float> partial(static_cast<size_t>(count - n) * K);
            #pragma omp for collapse(2) schedule(static)
            for (int r = 0; r < grid; ++r) {
                for (size_t j = 0; j < sites.size(); ++j) {
                    const int s = sites[j];
                    const float* base = matrices.data() + r * rate_stride;
                    auto incoming = [&](int v) -> const float* {
                        if (v >= n) return partial.data() + static_cast<size_t>(v - n) * K;
                        const int obs = std::min(K, static_cast<int>(patterns.taxon_major[v * site_count + s]));
                        return base + static_cast<size_t>(v) * stride + obs * K;
                    };
                    double ll = 0;
                    for (const auto& task : tasks) {
                        const auto* a = incoming(task.a);
                        const auto* b = incoming(task.b);
                        if (task.c >= 0) {
                            const auto* c = incoming(task.c);
                            double p = 0;
                            for (int k = 0; k < K; ++k)
                                p += model.pi[k] * a[k] * b[k] * c[k];
                            ll += std::log(std::max(p, 1e-100));
                            continue;
                        }
                        alignas(64) float product[K];
                        float scale = 1e-35f;
                        #pragma omp simd reduction(max:scale)
                        for (int k = 0; k < K; ++k) {
                            product[k] = a[k] * b[k];
                            scale = std::max(scale, product[k]);
                        }
                        auto* output = partial.data() + static_cast<size_t>(task.node - n) * K;
                        apply_matrix<K>(product, base + static_cast<size_t>(task.node) * stride, output);
                        const float inv = 1.0f / scale;
                        for (int k = 0; k < K; ++k) output[k] *= inv;
                        ll += std::log(scale);
                    }
                    result[static_cast<size_t>(r) * sites.size() + j] = ll;
                }
            }
        }
        return result;
    }
};

template<int K>
RateFit fit_rate_distribution(const Tree& tree, const Patterns& patterns, const Substitution<K>& model,
                              const TerminalComposition<K>& composition, double initial_alpha) {
    const int n = tree.leaves;
    const size_t site_count = patterns.column.size();
    if (n < 8 || site_count < 45 || std::getenv("RILL_ALPHA")) return {initial_alpha, 1};
    const size_t cap = K == 4 ? 800 : 420;
    const size_t max_sites = std::clamp(size_t(4800000) / (n * K), size_t(70), cap);
    const size_t ns = std::min(site_count, max_sites);
    std::vector<int> sites;
    sites.reserve(ns);
    for (size_t j = 0; j < ns; ++j) sites.push_back((j * site_count + site_count / 2) / ns);

    constexpr int bins = 22;
    std::vector<double> rates(bins);
    const double min_log = std::log(0.013);
    const double max_log = std::log(8.0);
    const double step = (max_log - min_log) / (bins - 1);
    for (int r = 0; r < bins; ++r) rates[r] = std::exp(min_log + r * step);
    FixedRateScorer<K> scorer(tree, patterns, model, composition);
    auto sampled = scorer.score(rates, sites);
    for (size_t s = 0; s < ns; ++s) {
        double best = -std::numeric_limits<double>::infinity();
        for (int r = 0; r < bins; ++r) best = std::max(best, sampled[r * ns + s]);
        for (int r = 0; r < bins; ++r) sampled[r * ns + s] = std::exp(sampled[r * ns + s] - best);
    }
    auto mixture_score = [&](double alpha, double scale) {
        std::array<double, bins> weights{};
        double previous = 0;
        for (int r = 0; r < bins - 1; ++r) {
            const double cut = std::exp(min_log + (r + 0.5) * step);
            const double edge = gamma_cdf(alpha, cut * alpha / scale);
            weights[r] = edge - previous;
            previous = edge;
        }
        weights.back() = 1 - previous;
        double value = 0;
        for (size_t s = 0; s < ns; ++s) {
            double sum = 0;
            for (int r = 0; r < bins; ++r) sum += weights[r] * sampled[r * ns + s];
            value += patterns.count[sites[s]] * std::log(std::max(1e-150, sum));
        }
        return value;
    };
    RateFit answer{initial_alpha, 1};
    double best = mixture_score(answer.alpha, answer.scale);
    for (double alpha : {0.18, 0.28, 0.43, 0.65, 0.95, 1.4, 2.0, 3.1, 4.8, 7.4, 11.0, 18.0, 28.0}) {
        for (double scale : {0.66, 0.82, 1.0, 1.22, 1.48}) {
            const double value = mixture_score(alpha, scale);
            if (value > best) {
                best = value;
                answer = {alpha, scale};
            }
        }
    }
    for (double step_size : {0.11, 0.052}) {
        const RateFit base = answer;
        for (int i = -2; i <= 2; ++i) {
            for (int j = -2; j <= 2; ++j) {
                const double alpha = std::clamp(base.alpha * std::exp(step_size * i), 0.14, 28.0);
                const double scale = std::clamp(base.scale * std::exp(step_size * j), 0.55, 1.75);
                const double value = mixture_score(alpha, scale);
                if (value > best) {
                    best = value;
                    answer = {alpha, scale};
                }
            }
        }
    }
    return answer;
}

} // namespace phylo
