#pragma once

#include "model_fit.hpp"
#if defined(__F16C__)
#include <immintrin.h>
#endif

namespace phylo {

struct SearchOptions {
    int rounds = 10;
    int length_rounds = 3;
    double alpha = 1;
    bool trace = false;
};

inline bool trace_enabled() {
    return std::getenv("RILL_TRACE") != nullptr;
}

struct BranchFit {
    double length;
    double score;
};

struct Derivatives {
    double score = 0;
    double first = 0;
    double second = 0;
};

template<int K, int R>
class LikelihoodSearch {
    static constexpr int stride = K * R;
    static constexpr int max_classes = 7;
    static constexpr int transition_stride = K * (K + 1) * R;
    static constexpr double shortest = 0.0001;
    static constexpr double longest = 8.0;

    const Patterns& patterns;
    Tree& tree;
    const int n;
    const int sites;
    const int directions;
    const size_t slab;
    const size_t work;
    const bool compact;
    const bool multiple_loci;
    Substitution<K> model;
    Mat<K> exchange;
    const TerminalComposition<K>& composition;
    std::array<double, R> rates;

    struct DataClass {
        Substitution<K> substitution;
        double multiplier;
    };
    std::vector<DataClass> classes;
    std::vector<int> site_class;
    std::array<std::array<double, stride>, max_classes> eigen_rates{};
    std::vector<float> partials;
    std::vector<uint16_t> half_partials;
    std::vector<size_t> offsets;
    std::vector<float> transitions;

    struct Partition {
        int begin, end, columns;
    };
    std::vector<Partition> partitions;
    int presence_words = 0;
    std::vector<uint64_t> presence;

    struct Edge {
        int a, b, ab, ba;
        double length;
    };

    struct Side {
        int node, toward;
    };

    struct Move {
        int a = -1, b = -1, x = -1, y = -1;
        double length = 0, gain = 0;
    };

    struct Coefficients {
        std::vector<float> data;
        std::vector<float> zero;
        explicit Coefficients(int sites) : data(static_cast<size_t>(sites) * stride), zero(sites) {}
    };

    int direction(int a, int slot) const {
        return a < n ? a : n + 3 * (a - n) + slot;
    }

    size_t location(int id, int s, int r = 0) const {
        return offsets[id] + static_cast<size_t>(s) * stride + r * K;
    }

    void load_half(size_t at, float* output) const {
#if defined(__F16C__)
        const auto* input = half_partials.data() + at;
        int k = 0;
        for (; k + 8 <= K; k += 8) {
            const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(input + k));
            _mm256_storeu_ps(output + k, _mm256_cvtph_ps(v));
        }
        if (k < K) {
            const auto v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input + k));
            _mm_storeu_ps(output + k, _mm_cvtph_ps(v));
        }
#else
        (void)at;
        (void)output;
#endif
    }

    void store_half(size_t at, const float* input) {
#if defined(__F16C__)
        auto* output = half_partials.data() + at;
        int k = 0;
        for (; k + 8 <= K; k += 8) {
            const auto v = _mm256_cvtps_ph(_mm256_loadu_ps(input + k), _MM_FROUND_TO_NEAREST_INT);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output + k), v);
        }
        if (k < K) {
            const auto v = _mm_cvtps_ph(_mm_loadu_ps(input + k), _MM_FROUND_TO_NEAREST_INT);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(output + k), v);
        }
#else
        (void)at;
        (void)input;
#endif
    }

    const float* matrix(int id, int r, int cls) const {
        return transitions.data() + (static_cast<size_t>(id) * classes.size() + cls) * transition_stride
               + r * (K + 1) * K;
    }

    float* matrix(int id, int r, int cls) {
        return const_cast<float*>(std::as_const(*this).matrix(id, r, cls));
    }

    int observed(int tip, int s) const {
        return std::min(K, static_cast<int>(patterns.taxon_major[static_cast<size_t>(tip) * sites + s]));
    }

    const float* incoming(int id, int s, int r, float* expanded) const {
        if (id < n) return matrix(id, r, site_class[s]) + observed(id, s) * K;
        if (!compact) return partials.data() + location(id, s, r);
        load_half(location(id, s, r), expanded);
        return expanded;
    }

    std::array<int, 2> inward(int node, int except) const {
        std::array<int, 2> ids{};
        int j = 0;
        const auto& v = tree.nodes[node];
        for (int k = 0; k < v.degree; ++k) {
            const int u = v.neighbor[k];
            if (u != except) ids[j++] = direction(u, tree.slot(u, node));
        }
        return ids;
    }

    std::array<Side, 2> neighbors(int node, int except) const {
        std::array<Side, 2> sides{};
        int j = 0;
        const auto& v = tree.nodes[node];
        for (int k = 0; k < v.degree; ++k) {
            const int u = v.neighbor[k];
            if (u != except) sides[j++] = {u, direction(u, tree.slot(u, node))};
        }
        return sides;
    }

    std::vector<Edge> edges() const {
        std::vector<Edge> result;
        result.reserve(tree.nodes.size() - 1);
        for (int a = 0; a < static_cast<int>(tree.nodes.size()); ++a) {
            const auto& node = tree.nodes[a];
            for (int k = 0; k < node.degree; ++k) {
                const int b = node.neighbor[k];
                if (a < b)
                    result.push_back({a, b, direction(a, k), direction(b, tree.slot(b, a)),
                                      std::clamp(static_cast<double>(node.length[k]), shortest, longest)});
            }
        }
        return result;
    }

    struct MessageTask {
        int id, left, right;
    };

    MessageTask message_task(int node, int to) const {
        const auto ids = inward(node, to);
        return {direction(node, tree.slot(node, to)), ids[0], ids[1]};
    }

    void transport(const MessageTask& task, int begin, int end) {
        for (int s = begin; s < end; ++s) {
            alignas(64) float product[stride];
            float scale = 1e-35f;
            for (int r = 0; r < R; ++r) {
                alignas(64) float x[K], y[K];
                const auto* pa = incoming(task.left, s, r, x);
                const auto* pb = incoming(task.right, s, r, y);
                #pragma omp simd reduction(max:scale)
                for (int k = 0; k < K; ++k) {
                    const float x = pa[k] * pb[k];
                    product[r * K + k] = x;
                    scale = std::max(scale, x);
                }
            }
            const float inv = 1.0f / scale;
            for (int r = 0; r < R; ++r) {
                alignas(64) float expanded[K];
                const size_t at = location(task.id, s, r);
                auto* out = compact ? expanded : partials.data() + at;
                apply_matrix<K>(product + r * K, matrix(task.id, r, site_class[s]), out);
                #pragma omp simd
                for (int k = 0; k < K; ++k) out[k] *= inv;
                if (compact) store_half(at, out);
            }
        }
    }

    void populate() {
        std::vector<int> parent;
        const int root = static_cast<int>(tree.nodes.size()) - 1;
        const auto order = tree_order(tree, root, parent);
        auto all_edges = edges();
        #pragma omp parallel for schedule(static) if(work >= 300000)
        for (size_t j = 0; j < all_edges.size(); ++j) {
            const auto& edge = all_edges[j];
            for (int cls = 0; cls < static_cast<int>(classes.size()); ++cls) {
                const auto& entry = classes[cls];
                for (int r = 0; r < R; ++r) {
                    float* ab = matrix(edge.ab, r, cls);
                    float* ba = matrix(edge.ba, r, cls);
                    entry.substitution.transition(edge.length * rates[r] * entry.multiplier, ab);
                    std::fill(ab + K * K, ab + (K + 1) * K, 1);
                    std::copy(ab, ab + (K + 1) * K, ba);
                    if (edge.a < n) {
                        const auto* channel = composition.row(edge.a, 0);
                        if (channel)
                            for (int c = 0; c < K; ++c) apply_matrix<K>(channel + c * K, ba, ab + c * K);
                    }
                }
            }
        }

        std::vector<MessageTask> tasks;
        tasks.reserve(directions - n);
        for (auto it = order.rbegin(); it != order.rend(); ++it) {
            const int v = *it;
            if (v != root && v >= n) tasks.push_back(message_task(v, parent[v]));
        }
        for (const int v : order) {
            if (v < n) continue;
            const auto& node = tree.nodes[v];
            for (int k = 0; k < node.degree; ++k) {
                const int u = node.neighbor[k];
                if (u >= n && u != parent[v]) tasks.push_back(message_task(v, u));
            }
        }
        // Terminal edges can be fitted from their inputs without storing interior-to-tip messages.
        for (size_t i = 0; i < tasks.size(); ++i) offsets[tasks[i].id] = i * slab;
        if (presence_words > 0) {
            for (const auto& task : tasks) {
                auto* dest = presence.data() + static_cast<size_t>(task.id) * presence_words;
                const auto* left = presence.data() + static_cast<size_t>(task.left) * presence_words;
                const auto* right = presence.data() + static_cast<size_t>(task.right) * presence_words;
                for (int w = 0; w < presence_words; ++w) dest[w] = left[w] | right[w];
            }
        }
        constexpr int block = K == 4 ? 96 : 32;
        const int blocks = (sites + block - 1) / block;
        #pragma omp parallel for schedule(static) if(work >= 160000)
        for (int b = 0; b < blocks; ++b) {
            const int start = b * block, end = std::min(sites, start + block);
            for (const auto& task : tasks) transport(task, start, end);
        }
    }

    void local_state(int tip, const std::array<int, 2>& sides, int s, int r, float* out) const {
        if (tip >= 0) {
            const int state = observed(tip, s);
            const auto* channel = state != K ? composition.row(tip, state) : nullptr;
            if (channel) std::copy(channel, channel + K, out);
            else for (int k = 0; k < K; ++k) out[k] = static_cast<float>(state == K || state == k);
        } else {
            alignas(64) float x[K], y[K];
            const auto* a = incoming(sides[0], s, r, x);
            const auto* b = incoming(sides[1], s, r, y);
            for (int k = 0; k < K; ++k) out[k] = a[k] * b[k];
        }
    }

    double project_pair(const float* a, const float* b, float* out, const Substitution<K>& sub) const {
        alignas(64) float x[K], y[K];
        apply_matrix<K>(a, sub.basis.data(), x);
        apply_matrix<K>(b, sub.basis.data(), y);
        double at_zero = 0;
        for (int k = 0; k < K; ++k) {
            out[k] = x[k] * y[k];
            at_zero += sub.pi[k] * static_cast<double>(a[k]) * b[k];
        }
        return at_zero;
    }

    void coefficients(const std::array<int, 2>& left, const std::array<int, 2>& right,
                      int left_tip, int right_tip, Coefficients& coefficients) const {
        for (int s = 0; s < sites; ++s) {
            double at_zero = 0;
            auto* out = coefficients.data.data() + static_cast<size_t>(s) * stride;
            for (int r = 0; r < R; ++r) {
                alignas(64) float a[K], b[K];
                local_state(left_tip, left, s, r, a);
                local_state(right_tip, right, s, r, b);
                at_zero += project_pair(a, b, out + r * K, classes[site_class[s]].substitution);
            }
            coefficients.zero[s] = static_cast<float>(at_zero);
        }
    }

    Derivatives evaluate(const Coefficients& coef, double t, bool derivatives, int begin, int end,
                         int single_class = -1) const {
        Derivatives result;
        alignas(64) double f[max_classes][stride], d[max_classes][stride], h[max_classes][stride];
        const bool short_edge = t < 0.1;
        const int first = single_class < 0 ? 0 : single_class;
        const int last = single_class < 0 ? static_cast<int>(classes.size()) : single_class + 1;
        for (int cls = first; cls < last; ++cls) {
            for (int k = 0; k < stride; ++k) {
                const double lambda = eigen_rates[cls][k];
                const double ex = std::exp(t * lambda);
                f[cls][k] = short_edge ? std::expm1(t * lambda) : ex;
                d[cls][k] = ex * lambda;
                h[cls][k] = d[cls][k] * lambda;
            }
        }
        for (int s = begin; s < end; ++s) {
            const float* v = coef.data.data() + static_cast<size_t>(s) * stride;
            const int cls = site_class[s];
            double p = 0, q = 0, z = 0;
            if (derivatives) {
                #pragma omp simd reduction(+:p,q,z)
                for (int k = 0; k < stride; ++k) {
                    p += v[k] * f[cls][k];
                    q += v[k] * d[cls][k];
                    z += v[k] * h[cls][k];
                }
            } else {
                #pragma omp simd reduction(+:p)
                for (int k = 0; k < stride; ++k) p += v[k] * f[cls][k];
            }
            if (short_edge) p += coef.zero[s];
            p = std::max(p, 1e-65);
            const double copies = patterns.count[s];
            result.score += copies * std::log(p);
            if (derivatives) {
                const double ratio = q / p;
                result.first += copies * ratio;
                result.second += copies * (z / p - ratio * ratio);
            }
        }
        return result;
    }

    BranchFit fit(const Coefficients& coef, double initial, int iterations, int begin = 0,
                  int end = -1, int single_class = -1) const {
        if (end < 0) end = sites;
        double lo = shortest, hi = longest;
        double x = std::clamp(initial, lo, hi);
        auto at = evaluate(coef, x, true, begin, end, single_class);
        BranchFit best{x, at.score};
        for (int j = 0; j < iterations; ++j) {
            if (std::abs(at.first) < 0.008) break;
            if (at.first > 0) lo = x;
            else hi = x;
            if (hi - lo < 1e-5 * (1 + x)) break;
            double next = at.second < 0 ? x - at.first / at.second : -1;
            if (next < shortest && x < 0.03 && at.first < 0) next = shortest;
            if (next < lo || next > hi) {
                if (at.first > 0) next = std::min(hi, x + std::max(0.04, 0.6 * x));
                else next = std::max(lo, x - std::max(0.04, 0.6 * x));
                if (next == lo || next == hi) {
                    if (lo != shortest && hi != longest) next = (lo + hi) * 0.5;
                }
            }
            if (std::abs(next - x) < 5e-6 * (1 + x)) break;
            x = next;
            at = evaluate(coef, x, true, begin, end, single_class);
            if (at.score > best.score) best = {x, at.score};
        }
        return best;
    }

    class LocalWorkspace {
        static constexpr int max_tips = 5;
        static constexpr int max_directions = 3 * (2 * max_tips - 2);
        const LikelihoodSearch& search;
        std::vector<float> terminal;
        std::vector<float> partial;
        std::array<bool, max_directions> valid{};
        Coefficients coef;

        const float* array(const Tree& local, int node, int toward) const {
            const int id = 3 * node + local.slot(node, toward);
            return partial.data() + static_cast<size_t>(id) * search.slab;
        }

        std::array<int, 2> children(const Tree& local, int node, int toward) const {
            std::array<int, 2> result{};
            int index = 0;
            const auto& row = local.nodes[node];
            for (int k = 0; k < row.degree; ++k)
                if (row.neighbor[k] != toward) result[index++] = row.neighbor[k];
            return result;
        }

        void invalidate(const Tree& local, int node, int toward) {
            const int id = 3 * node + local.slot(node, toward);
            valid[id] = false;
            if (toward < local.leaves) return;
            for (const int next : children(local, toward, node)) invalidate(local, toward, next);
        }

        void materialize(const Tree& local, int node, int toward) {
            const int slot = local.slot(node, toward);
            const int id = 3 * node + slot;
            if (valid[id]) return;
            valid[id] = true;
            auto* out = partial.data() + static_cast<size_t>(id) * search.slab;
            const double len = std::clamp(static_cast<double>(local.nodes[node].length[slot]), shortest, longest);
            alignas(64) float matrices[R * K * K];
            for (int r = 0; r < R; ++r) search.model.transition(search.rates[r] * len, matrices + r * K * K);
            const bool tip = node < local.leaves;
            const auto input = prepare_side(local, node, toward);
            for (int s = 0; s < search.sites; ++s) {
                for (int r = 0; r < R; ++r) {
                    const size_t offset = static_cast<size_t>(s) * stride + r * K;
                    alignas(64) float product[K];
                    const float* a = input[0] + offset;
                    if (!tip) {
                        const float* b = input[1] + offset;
                        for (int k = 0; k < K; ++k) product[k] = a[k] * b[k];
                        a = product;
                    }
                    apply_matrix<K>(a, matrices + r * K * K, out + offset);
                }
            }
        }

        std::array<const float*, 2> prepare_side(const Tree& local, int node, int toward) {
            if (node < local.leaves)
                return {terminal.data() + static_cast<size_t>(node) * search.slab, nullptr};
            const auto input = children(local, node, toward);
            for (const int side : input) materialize(local, side, node);
            return {array(local, input[0], node), array(local, input[1], node)};
        }

        BranchFit update(Tree& local, int a, int b, int iterations) {
            const auto left = prepare_side(local, a, b);
            const auto right = prepare_side(local, b, a);
            for (int s = 0; s < search.sites; ++s) {
                double at_zero = 0;
                for (int r = 0; r < R; ++r) {
                    const size_t offset = static_cast<size_t>(s) * stride + r * K;
                    alignas(64) float product_a[K], product_b[K];
                    const float* x = left[0] + offset;
                    const float* y = right[0] + offset;
                    if (left[1]) {
                        const float* other = left[1] + offset;
                        for (int k = 0; k < K; ++k) product_a[k] = x[k] * other[k];
                        x = product_a;
                    }
                    if (right[1]) {
                        const float* other = right[1] + offset;
                        for (int k = 0; k < K; ++k) product_b[k] = y[k] * other[k];
                        y = product_b;
                    }
                    at_zero += search.project_pair(x, y, coef.data.data() + offset, search.model);
                }
                coef.zero[s] = static_cast<float>(at_zero);
            }
            const double len = local.nodes[a].length[local.slot(a, b)];
            if (iterations == 0)
                return {len, search.evaluate(coef, len, false, 0, search.sites).score};
            const auto result = search.fit(coef, len, iterations);
            if (std::abs(result.length - len) > 0.000001) {
                local.set_length(a, b, result.length);
                invalidate(local, a, b);
                invalidate(local, b, a);
            }
            return result;
        }

    public:
        explicit LocalWorkspace(const LikelihoodSearch& search)
            : search(search), terminal(max_tips * search.slab), partial(max_directions * search.slab),
              coef(search.sites) {}

        void load(const Side* sides, const int* center, int count) {
            for (int i = 0; i < count; ++i) {
                const int node = sides[i].node;
                const int tip = node < search.n ? node : -1;
                const auto outside = tip >= 0 ? std::array<int, 2>{} : search.inward(node, center[i]);
                float* output = terminal.data() + i * search.slab;
                for (int s = 0; s < search.sites; ++s) {
                    float* dest = output + static_cast<size_t>(s) * stride;
                    float scale = 1e-35f;
                    for (int r = 0; r < R; ++r) {
                        search.local_state(tip, outside, s, r, dest + r * K);
                        for (int k = 0; k < K; ++k) scale = std::max(scale, dest[r * K + k]);
                    }
                    const float inv = 1.0f / scale;
                    for (int k = 0; k < stride; ++k) dest[k] *= inv;
                }
            }
        }

        double fit_local(Tree& local, int sweeps, bool flanks, int iterations) {
            valid.fill(false);
            const int count = static_cast<int>(local.nodes.size());
            const int first = local.leaves;
            if (sweeps == 0) return update(local, first, first + 1, 0).score;
            double score = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < sweeps; ++i) {
                if (flanks) {
                    for (int tip = 0; tip < first; ++tip)
                        update(local, tip, local.nodes[tip].neighbor[0], iterations);
                }
                for (int node = count - 1; node > first; --node)
                    score = update(local, node - 1, node, iterations).score;
            }
            return score;
        }
    };

    struct LocalMove {
        std::array<Side, 5> sides{};
        std::array<int, 5> from{}, to{};
        std::array<float, 5> flank{};
        std::array<int, 3> core{};
        std::array<float, 2> core_length{};
        int tips = 0;
        double gain = 0;
    };

    LocalMove local_move(const Tree& best, double gain, const std::array<int, 3>& center,
                         const std::array<Side, 5>& sides, const std::array<int, 5>& from) const {
        LocalMove result;
        result.tips = best.leaves;
        result.gain = gain;
        result.sides = sides;
        result.core = center;
        result.from = from;
        for (int i = 0; i < best.leaves; ++i) {
            result.to[i] = center[best.nodes[i].neighbor[0] - best.leaves];
            result.flank[i] = best.nodes[i].length[0];
        }
        result.core_length[0] = best.nodes[best.leaves].length[best.slot(best.leaves, best.leaves + 1)];
        if (best.leaves == 5) result.core_length[1] = best.nodes[6].length[best.slot(6, 7)];
        return result;
    }

    int apply_local_moves(std::vector<LocalMove>& candidates) {
        std::stable_sort(candidates.begin(), candidates.end(), [](const LocalMove& a, const LocalMove& b) {
            return a.gain > b.gain;
        });
        std::vector<bool> blocked(tree.nodes.size());
        int accepted = 0;
        for (const auto& move : candidates) {
            if (move.tips == 0 || move.gain <= 0.02) break;
            bool overlaps = false;
            for (int i = 0; i < move.tips - 2; ++i) overlaps |= blocked[move.core[i]];
            if (overlaps) continue;
            for (int i = 0; i < move.tips; ++i) tree.disconnect(move.from[i], move.sides[i].node);
            for (int i = 0; i < move.tips; ++i) tree.connect(move.to[i], move.sides[i].node, move.flank[i]);
            for (int i = 0; i < move.tips - 3; ++i)
                tree.set_length(move.core[i], move.core[i + 1], move.core_length[i]);
            for (int i = 0; i < move.tips - 2; ++i) {
                const int v = move.core[i];
                blocked[v] = true;
                for (int j = 0; j < tree.nodes[v].degree; ++j) blocked[tree.nodes[v].neighbor[j]] = true;
            }
            ++accepted;
        }
        return accepted;
    }

    static Tree quartet_tree(const std::array<float, 5>& outer, int topology, double middle) {
        Tree local(4);
        local.add_node();
        local.add_node();
        local.connect(4, 5, middle);
        const int companion = topology + 1;
        for (int i = 0; i < 4; ++i) local.connect(i, i == 0 || i == companion ? 4 : 5, outer[i]);
        return local;
    }

    static Tree quintet_tree(const std::array<float, 5>& outer, int singleton, int partner,
                             double left, double right) {
        Tree local(5);
        for (int i = 0; i < 3; ++i) local.add_node();
        local.connect(5, 6, left);
        local.connect(6, 7, right);
        const int first = singleton == 0 ? 1 : 0;
        for (int i = 0; i < 5; ++i) {
            const int center = i == singleton ? 6 : (i == first || i == partner ? 5 : 7);
            local.connect(i, center, outer[i]);
        }
        return local;
    }

    LocalMove quartet_move(const Edge& e, LocalWorkspace& workspace) const {
        const auto a = neighbors(e.a, e.b);
        const auto b = neighbors(e.b, e.a);
        const std::array<Side, 5> side{a[0], a[1], b[0], b[1], {}};
        const std::array<int, 5> from{e.a, e.a, e.b, e.b, -1};
        const std::array<int, 3> core{e.a, e.b, -1};
        std::array<float, 5> outer{};
        for (int i = 0; i < 4; ++i)
            outer[i] = tree.nodes[from[i]].length[tree.slot(from[i], side[i].node)];
        workspace.load(side.data(), from.data(), 4);

        Tree current = quartet_tree(outer, 0, e.length);
        const double original = workspace.fit_local(current, 2, true, 5);
        for (int i = 0; i < 4; ++i) outer[i] = current.nodes[i].length[0];
        LocalMove best;
        const double start = std::clamp(e.length * 0.30, 0.003, 0.075);
        for (int split = 1; split < 3; ++split) {
            Tree alternate = quartet_tree(outer, split, start);
            const double trial = workspace.fit_local(alternate, 1, true, 5);
            if (trial + 1.25 < original) continue;
            const double score = workspace.fit_local(alternate, 1, true, 5);
            if (score > original + best.gain + 0.02)
                best = local_move(alternate, score - original, core, side, from);
        }
        return best;
    }

    int quartet_round() {
        if (!partitions.empty()) return 0;
        auto all_edges = edges();
        all_edges.erase(std::remove_if(all_edges.begin(), all_edges.end(),
                                       [this](const Edge& e) { return e.a < n || e.b < n; }),
                        all_edges.end());
        const size_t max_edges = std::clamp(size_t(9300000) / slab, size_t(12), size_t(900));
        if (all_edges.size() > max_edges) {
            std::stable_sort(all_edges.begin(), all_edges.end(), [](const Edge& a, const Edge& b) {
                return a.length < b.length;
            });
            all_edges.resize(max_edges);
        }
        std::vector<LocalMove> proposed(all_edges.size());
        #pragma omp parallel if(work >= 120000)
        {
            LocalWorkspace workspace(*this);
            #pragma omp for schedule(dynamic, 2)
            for (size_t j = 0; j < all_edges.size(); ++j) proposed[j] = quartet_move(all_edges[j], workspace);
        }
        return apply_local_moves(proposed);
    }

    struct Quintet {
        int a, b, c;
        double ab, bc;
    };

    LocalMove quintet_move(const Quintet& q, LocalWorkspace& workspace) const {
        const auto l = neighbors(q.a, q.b);
        const auto r = neighbors(q.c, q.b);
        int middle = -1;
        for (const int v : tree.nodes[q.b].neighbor)
            if (v != q.a && v != q.c) middle = v;
        const std::array<Side, 5> side{l[0], l[1], r[0], r[1],
                                      {middle, direction(middle, tree.slot(middle, q.b))}};
        const std::array<int, 5> from{q.a, q.a, q.c, q.c, q.b};
        const std::array<int, 3> core{q.a, q.b, q.c};
        std::array<float, 5> outer{};
        for (int i = 0; i < 5; ++i)
            outer[i] = tree.nodes[from[i]].length[tree.slot(from[i], side[i].node)];
        workspace.load(side.data(), from.data(), 5);
        Tree current = quintet_tree(outer, 4, 1, q.ab, q.bc);
        const double original = workspace.fit_local(current, 2, true, 5);
        std::array<float, 5> fitted_outer{};
        for (int i = 0; i < 5; ++i) fitted_outer[i] = current.nodes[i].length[0];

        struct Trial {
            double score;
            Tree tree;
        };
        std::vector<Trial> trials;
        trials.reserve(14);
        const double start = std::clamp(0.26 * (q.ab + q.bc), 0.004, 0.095);
        for (int singleton = 0; singleton < 5; ++singleton) {
            const int first = singleton == 0 ? 1 : 0;
            for (int partner = first + 1; partner < 5; ++partner) {
                if (partner == singleton || (singleton == 4 && partner == 1)) continue;
                Tree alternate = quintet_tree(fitted_outer, singleton, partner, start, start);
                const double score = workspace.fit_local(alternate, 1, false, 5);
                trials.push_back({score, std::move(alternate)});
            }
        }
        std::stable_sort(trials.begin(), trials.end(), [](const Trial& a, const Trial& b) { return a.score > b.score; });
        LocalMove best;
        for (size_t i = 0; i < std::min(size_t(3), trials.size()); ++i) {
            if (trials[i].score + 8.0 < original) break;
            const double score = workspace.fit_local(trials[i].tree, 2, true, 5);
            if (score > original + best.gain + 0.05)
                best = local_move(trials[i].tree, score - original, core, side, from);
        }
        return best;
    }

    int quintet_round() {
        if (!partitions.empty() || n < 5) return 0;
        std::vector<Quintet> quintets;
        for (int b = n; b < static_cast<int>(tree.nodes.size()); ++b) {
            const auto& node = tree.nodes[b];
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3;
                if (node.neighbor[i] < n || node.neighbor[j] < n) continue;
                quintets.push_back({node.neighbor[i], b, node.neighbor[j], node.length[i], node.length[j]});
            }
        }
        const size_t max_quintets = std::clamp(size_t(1650000) / slab, size_t(6), size_t(28));
        if (quintets.size() > max_quintets) {
            auto rank = [](const Quintet& q) { return std::min(q.ab, q.bc) + 0.25 * std::max(q.ab, q.bc); };
            std::stable_sort(quintets.begin(), quintets.end(),
                             [&](const Quintet& a, const Quintet& b) { return rank(a) < rank(b); });
            quintets.resize(max_quintets);
        }
        std::vector<LocalMove> proposed(quintets.size());
        #pragma omp parallel if(work >= 120000)
        {
            LocalWorkspace workspace(*this);
            #pragma omp for schedule(dynamic, 1)
            for (size_t j = 0; j < quintets.size(); ++j) proposed[j] = quintet_move(quintets[j], workspace);
        }
        return apply_local_moves(proposed);
    }

    struct Prune {
        int tip, joint;
        double rank;
    };

    struct Placement {
        int source = -1, joint = -1, a = -1, b = -1, u = -1, v = -1;
        float backbone = 0, first = 0, second = 0, stem = 0;
        double gain = 0;
        std::array<int, 12> touched{};
        int touched_count = 0;
    };

    class PlacementWorkspace {
        const LikelihoodSearch& search;
        const int radius;
        Coefficients coef;
        std::vector<float> source, left, right, attached_a, attached_b, spine;
        std::vector<double> backbone_log, reference_gene_score, reference_gene_coverage;
        std::vector<uint8_t> represented;
        std::array<int, 8> walk{};
        Prune pruned{};
        double original = 0;
        double reference_total = 0;
        double stem = 0;
        Placement best;

        void normalize(float* profile) const {
            float scale = 1e-35f;
            for (int i = 0; i < stride; ++i) scale = std::max(scale, profile[i]);
            const float inv = 1 / scale;
            for (int i = 0; i < stride; ++i) profile[i] *= inv;
        }

        void collect(int v, int excluded, float* dest) const {
            const int terminal = v < search.n ? v : -1;
            const auto sides = terminal >= 0 ? std::array<int, 2>{} : search.inward(v, excluded);
            for (int s = 0; s < search.sites; ++s) {
                float* out = dest + static_cast<size_t>(s) * stride;
                for (int r = 0; r < R; ++r) search.local_state(terminal, sides, s, r, out + r * K);
                normalize(out);
            }
        }

        void extend(const float* input, double length, float* output) const {
            if (length < 1e-8) {
                std::copy(input, input + search.slab, output);
                return;
            }
            alignas(64) float matrices[max_classes][R * K * K];
            for (size_t cls = 0; cls < search.classes.size(); ++cls) {
                const auto& entry = search.classes[cls];
                for (int r = 0; r < R; ++r)
                    entry.substitution.transition(length * search.rates[r] * entry.multiplier,
                                                  matrices[cls] + r * K * K);
            }
            for (int s = 0; s < search.sites; ++s) {
                const size_t base = static_cast<size_t>(s) * stride;
                const float* m = matrices[search.site_class[s]];
                for (int r = 0; r < R; ++r)
                    apply_matrix<K>(input + base + r * K, m + r * K * K, output + base + r * K);
            }
        }

        void combine(const float* prior, int outside, float* output) const {
            for (int s = 0; s < search.sites; ++s) {
                const size_t base = static_cast<size_t>(s) * stride;
                for (int r = 0; r < R; ++r) {
                    alignas(64) float expanded[K];
                    const auto* data = search.incoming(outside, s, r, expanded);
                    for (int k = 0; k < K; ++k)
                        output[base + r * K + k] = prior[base + r * K + k] * data[k];
                }
                normalize(output + base);
            }
        }

        bool has_signal(const float* row) const {
            for (int k = 1; k < stride; ++k)
                if (std::abs(row[k] - row[0]) > 0.0005f) return true;
            return false;
        }

        BranchFit attachment(double la, double lb, bool reference) {
            extend(left.data(), la, attached_a.data());
            extend(right.data(), lb, attached_b.data());
            double normalizer = 0;
            for (int s = 0; s < search.sites; ++s) {
                const size_t base = static_cast<size_t>(s) * stride;
                const auto& sub = search.classes[search.site_class[s]].substitution;
                double above_zero = 0;
                double backbone_probability = 0;
                for (int r = 0; r < R; ++r) {
                    alignas(64) float local[K];
                    const size_t at = base + r * K;
                    for (int k = 0; k < K; ++k) {
                        local[k] = attached_a[at + k] * attached_b[at + k];
                        backbone_probability += sub.pi[k] * local[k];
                    }
                    above_zero += search.project_pair(source.data() + at, local, coef.data.data() + at, sub);
                }
                coef.zero[s] = static_cast<float>(above_zero);
                const double scale = search.patterns.count[s] * std::log(std::max(1e-70, backbone_probability));
                normalizer += scale;
                if (!search.partitions.empty()) {
                    backbone_log[s] = scale;
                    represented[s] = has_signal(source.data() + base) &&
                                     has_signal(left.data() + base) && has_signal(right.data() + base);
                }
            }
            const auto optimum = search.fit(coef, stem, reference ? 7 : 5);
            const double score = optimum.score - normalizer;
            if (search.partitions.empty()) return {optimum.length, score};

            double support = 0;
            double assessable = 0;
            for (size_t j = 0; j < search.partitions.size(); ++j) {
                const auto& p = search.partitions[j];
                int observed = 0;
                double correction = 0;
                for (int s = p.begin; s < p.end; ++s) {
                    correction += backbone_log[s];
                    observed += represented[s];
                }
                const double w = observed >= 4 ? std::sqrt(static_cast<double>(observed) / (p.end - p.begin)) : 0;
                const int cls = search.site_class[p.begin];
                if (reference) {
                    reference_gene_coverage[j] = w;
                    if (w > 0) reference_gene_score[j] =
                        search.fit(coef, optimum.length, 6, p.begin, p.end, cls).score - correction;
                } else if (w > 0 && reference_gene_coverage[j] > 0) {
                    const double importance = std::min(w, reference_gene_coverage[j]);
                    const double ll = search.fit(coef, optimum.length, 4, p.begin, p.end, cls).score - correction;
                    const double delta = ll - reference_gene_score[j];
                    const double soften = 1.45 + 0.045 * std::sqrt(p.columns);
                    support += importance * std::tanh(delta / soften);
                    assessable += importance;
                }
            }
            if (reference) {
                reference_total = score;
                return {optimum.length, 0};
            }
            const double general_gain = score - reference_total;
            if (assessable < 0.02) return {optimum.length, 0};
            return {optimum.length, support + 0.08 * std::tanh(general_gain * 0.14)};
        }

        void explore(int v, int previous, int depth) {
            if (v < search.n || depth >= radius) return;
            walk[depth] = v;
            const auto here = search.neighbors(v, previous);
            const float* backward = spine.data() + depth * search.slab;
            for (int side = 0; side < 2; ++side) {
                const int u = here[side].node;
                const double len = std::max(2 * shortest,
                    static_cast<double>(search.tree.nodes[v].length[search.tree.slot(v, u)]));
                combine(backward, here[1 - side].toward, left.data());
                collect(u, v, right.data());
                if (depth + 1 < radius && u >= search.n) {
                    extend(left.data(), len, spine.data() + (depth + 1) * search.slab);
                }
                double fraction = 0.5;
                auto trial = attachment(len * fraction, len * (1 - fraction), false);
                if (trial.score > original + best.gain - 0.05 && len > 0.018) {
                    for (const double alternative : {0.23, 0.77}) {
                        const auto test = attachment(len * alternative, len * (1 - alternative), false);
                        if (test.score > trial.score) {
                            trial = test;
                            fraction = alternative;
                        }
                    }
                }
                const double gain = trial.score - original;
                if (gain > best.gain + 0.08) {
                    best.u = v;
                    best.v = u;
                    best.first = len * fraction;
                    best.second = len * (1 - fraction);
                    best.stem = trial.length;
                    best.gain = gain;
                    best.touched_count = 5;
                    best.touched[4] = u;
                    for (int j = 0; j <= depth; ++j) best.touched[best.touched_count++] = walk[j];
                }
                explore(u, v, depth + 1);
            }
        }

    public:
        PlacementWorkspace(const LikelihoodSearch& search, int radius)
            : search(search), radius(radius), coef(search.sites), source(search.slab), left(search.slab),
              right(search.slab), attached_a(search.slab), attached_b(search.slab), spine(radius * search.slab),
              backbone_log(search.partitions.empty() ? 0 : search.sites),
              reference_gene_score(search.partitions.size()), reference_gene_coverage(search.partitions.size()),
              represented(search.partitions.empty() ? 0 : search.sites) {}

        Placement try_prune(const Prune& candidate) {
            pruned = candidate;
            const int joint = pruned.joint;
            const int source_node = pruned.tip;
            const auto flank = search.neighbors(joint, source_node);
            const int a = flank[0].node, b = flank[1].node;
            const double la = std::max(shortest, static_cast<double>(
                search.tree.nodes[joint].length[search.tree.slot(joint, a)]));
            const double lb = std::max(shortest, static_cast<double>(
                search.tree.nodes[joint].length[search.tree.slot(joint, b)]));
            stem = std::max(shortest, static_cast<double>(
                search.tree.nodes[joint].length[search.tree.slot(joint, source_node)]));
            collect(source_node, joint, source.data());
            collect(a, joint, left.data());
            collect(b, joint, right.data());
            const auto baseline = attachment(la, lb, true);
            original = baseline.score;
            stem = baseline.length;
            best = {};
            best.source = source_node;
            best.joint = joint;
            best.a = a;
            best.b = b;
            best.backbone = la + lb;
            best.touched[0] = joint;
            best.touched[1] = source_node;
            best.touched[2] = a;
            best.touched[3] = b;
            for (const int target : {a, b}) {
                if (target < search.n) continue;
                collect(target == a ? b : a, joint, left.data());
                extend(left.data(), la + lb, spine.data());
                explore(target, joint, 0);
            }
            return best;
        }
    };

    int placement_round() {
        if (n < 6) return 0;
        std::vector<Prune> candidates;
        candidates.reserve(tree.nodes.size() * 2);
        for (int joint = n; joint < static_cast<int>(tree.nodes.size()); ++joint) {
            const auto& node = tree.nodes[joint];
            for (int i = 0; i < 3; ++i) {
                const int a = (i + 1) % 3, b = (i + 2) % 3;
                if (node.neighbor[a] < n && node.neighbor[b] < n) continue;
                double short_side = 8.0, long_side = 0;
                if (node.neighbor[a] >= n) {
                    short_side = std::min(short_side, static_cast<double>(node.length[a]));
                    long_side = std::max(long_side, static_cast<double>(node.length[a]));
                }
                if (node.neighbor[b] >= n) {
                    short_side = std::min(short_side, static_cast<double>(node.length[b]));
                    long_side = std::max(long_side, static_cast<double>(node.length[b]));
                }
                const double rank = (0.02 + short_side + 0.2 * long_side) /
                                    (0.45 + std::min(2.0f, node.length[i]));
                candidates.push_back({node.neighbor[i], joint, rank});
            }
        }
        const size_t limit = std::clamp(size_t(2600000) / slab, size_t(10),
                                        size_t(partitions.empty() ? 84 : 48));
        if (candidates.size() > limit) {
            std::stable_sort(candidates.begin(), candidates.end(),
                             [](const Prune& a, const Prune& b) { return a.rank < b.rank; });
            candidates.resize(limit);
        }
        const int radius = partitions.empty() ? (work <= 180000 ? 4 : 3) : 2;
        std::vector<Placement> moves(candidates.size());
        #pragma omp parallel if(work >= 120000)
        {
            PlacementWorkspace workspace(*this, radius);
            #pragma omp for schedule(dynamic, 1)
            for (size_t i = 0; i < candidates.size(); ++i) moves[i] = workspace.try_prune(candidates[i]);
        }
        std::stable_sort(moves.begin(), moves.end(), [](const Placement& a, const Placement& b) {
            return a.gain > b.gain;
        });
        std::vector<bool> blocked(tree.nodes.size());
        int applied = 0;
        for (const auto& move : moves) {
            if (move.gain <= 0.12) break;
            bool overlaps = false;
            for (int i = 0; i < move.touched_count; ++i) overlaps |= blocked[move.touched[i]];
            if (overlaps) continue;
            tree.disconnect(move.joint, move.a);
            tree.disconnect(move.joint, move.b);
            tree.connect(move.a, move.b, move.backbone);
            tree.disconnect(move.u, move.v);
            tree.connect(move.joint, move.u, move.first);
            tree.connect(move.joint, move.v, move.second);
            tree.set_length(move.joint, move.source, move.stem);
            for (int i = 0; i < move.touched_count; ++i) blocked[move.touched[i]] = true;
            ++applied;
        }
        return applied;
    }

    double optimize_lengths(bool damp, int iterations) {
        const auto all_edges = edges();
        std::vector<double> lengths(all_edges.size());
        double change = 0;
        #pragma omp parallel if(work >= 160000)
        {
            Coefficients coef(sites);
            #pragma omp for schedule(dynamic, 4) reduction(+:change)
            for (size_t i = 0; i < all_edges.size(); ++i) {
                const auto& e = all_edges[i];
                std::array<int, 2> a{}, b{};
                if (e.a >= n) a = inward(e.a, e.b);
                if (e.b >= n) b = inward(e.b, e.a);
                coefficients(a, b, e.a < n ? e.a : -1, e.b < n ? e.b : -1, coef);
                const auto optimum = fit(coef, e.length, iterations);
                lengths[i] = damp ? 0.72 * optimum.length + 0.28 * e.length : optimum.length;
                change += std::abs(lengths[i] - e.length);
            }
        }
        for (size_t i = 0; i < all_edges.size(); ++i)
            tree.set_length(all_edges[i].a, all_edges[i].b, lengths[i]);
        return change / all_edges.size();
    }

    double locus_coverage(const Partition& p, const std::array<int, 4>& sides) const {
        const uint64_t* observed[4];
        for (int i = 0; i < 4; ++i)
            observed[i] = presence.data() + static_cast<size_t>(sides[i]) * presence_words;
        int covered = 0;
        const int first = p.begin / 64, last = (p.end - 1) / 64;
        for (int w = first; w <= last; ++w) {
            uint64_t decisive = observed[0][w] & observed[1][w] & observed[2][w] & observed[3][w];
            if (w == first) decisive &= UINT64_MAX << (p.begin % 64);
            if (w == last && p.end % 64 != 0) decisive &= (UINT64_C(1) << (p.end % 64)) - 1;
            covered += __builtin_popcountll(decisive);
        }
        return covered >= 4 ? std::sqrt(static_cast<double>(covered) / (p.end - p.begin)) : 0;
    }

    Move test_nni(const Edge& e, Coefficients& coef, int iterations,
                  std::vector<std::array<double, 3>>& per_locus, std::vector<double>& weights) const {
        const auto a = neighbors(e.a, e.b);
        const auto b = neighbors(e.b, e.a);
        std::array<BranchFit, 3> fitted{};
        const std::array<int, 4> sides{a[0].toward, a[1].toward, b[0].toward, b[1].toward};
        for (size_t j = 0; j < partitions.size(); ++j)
            weights[j] = locus_coverage(partitions[j], sides);
        const bool by_locus = std::any_of(weights.begin(), weights.end(), [](double x) { return x > 0; });
        for (int split = 0; split < 3; ++split) {
            if (split == 0)
                coefficients({a[0].toward, a[1].toward}, {b[0].toward, b[1].toward}, -1, -1, coef);
            else
                coefficients({a[0].toward, b[split - 1].toward},
                             {a[1].toward, b[2 - split].toward}, -1, -1, coef);
            const double start = split == 0 ? e.length : std::clamp(fitted[0].length * 0.18, 0.003, 0.06);
            fitted[split] = fit(coef, start, iterations);
            for (size_t j = 0; j < partitions.size(); ++j) {
                if (weights[j] == 0) continue;
                const auto& p = partitions[j];
                per_locus[j][split] = fit(coef, std::min(0.12, fitted[split].length),
                                          5, p.begin, p.end, site_class[p.begin]).score;
            }
        }

        std::array<double, 3> votes{};
        if (by_locus) {
            for (size_t j = 0; j < partitions.size(); ++j) {
                if (weights[j] == 0) continue;
                const auto& scores = per_locus[j];
                const double best = *std::max_element(scores.begin(), scores.end());
                const double softness = 0.9 + 0.05 * std::sqrt(partitions[j].columns);
                std::array<double, 3> support{};
                double sum = 0;
                for (int k = 0; k < 3; ++k) {
                    support[k] = std::exp((scores[k] - best) / softness);
                    sum += support[k];
                }
                for (int k = 0; k < 3; ++k) votes[k] += weights[j] * support[k] / sum;
            }
        }
        Move best;
        double minimum_gain = by_locus ? 0.035 : (compact ? 0.035 : 0.008);
        for (int i = 0; i < 2; ++i) {
            const double site_gain = fitted[i + 1].score - fitted[0].score;
            const double gain = by_locus
                ? votes[i + 1] - votes[0] + 0.08 * std::tanh(site_gain * 0.15)
                : site_gain;
            if (gain > minimum_gain) {
                double length = fitted[i + 1].length;
                if (by_locus && length < 0.002) length = std::min(0.04, std::max(0.004, e.length));
                best = {e.a, e.b, a[1].node, b[i].node, length, gain};
                minimum_gain = gain;
            }
        }
        return best;
    }

    int nni_round(int iterations) {
        auto all_edges = edges();
        all_edges.erase(std::remove_if(all_edges.begin(), all_edges.end(),
                                       [this](const Edge& e) { return e.a < n || e.b < n; }),
                        all_edges.end());
        std::vector<Move> candidates(all_edges.size());
        #pragma omp parallel if(work >= 160000)
        {
            Coefficients coef(sites);
            std::vector<std::array<double, 3>> per_locus(partitions.size());
            std::vector<double> weights(partitions.size());
            #pragma omp for schedule(dynamic, 4)
            for (size_t i = 0; i < all_edges.size(); ++i)
                candidates[i] = test_nni(all_edges[i], coef, iterations, per_locus, weights);
        }
        std::stable_sort(candidates.begin(), candidates.end(), [](const Move& a, const Move& b) {
            return a.gain > b.gain;
        });

        std::vector<bool> modified(tree.nodes.size());
        int moves = 0;
        for (const auto& move : candidates) {
            if (move.a < 0) break;
            if (modified[move.a] || modified[move.b]) continue;
            tree.exchange(move.a, move.x, move.b, move.y);
            tree.set_length(move.a, move.b, move.length);
            for (const int node : {move.a, move.b}) {
                modified[node] = true;
                for (int k = 0; k < tree.nodes[node].degree; ++k)
                    modified[tree.nodes[node].neighbor[k]] = true;
            }
            ++moves;
        }
        return moves;
    }

    void configure_classes(const Alignment& msa) {
        const size_t loci = msa.loci.size();
        site_class.assign(sites, 0);
        if (loci == 1) {
            classes.push_back({model, 1});
            return;
        }
        std::vector<int> group(loci);
        for (size_t i = 0; i < loci; ++i) {
            group[i] = loci <= max_classes ? static_cast<int>(i) :
                       std::clamp(static_cast<int>(std::lround(std::log(msa.loci[i].relative_rate) / 0.30)),
                                  -3, 3) + 3;
        }
        std::array<int, max_classes> index;
        index.fill(-1);
        for (int g = 0; g < max_classes; ++g) {
            std::array<double, K> pi{};
            double weight = 0;
            double sum_log_rate = 0;
            for (size_t i = 0; i < loci; ++i) {
                if (group[i] != g) continue;
                const auto& l = msa.loci[i];
                const double w = l.end - l.begin;
                weight += w;
                sum_log_rate += w * std::log(l.relative_rate);
                for (int c = 0; c < K; ++c) pi[c] += w * l.frequencies[c];
            }
            if (weight <= 0) continue;
            const double mixing = 0.8 * weight / (weight + 45);
            for (int c = 0; c < K; ++c) pi[c] = model.pi[c] * (1 - mixing) + mixing * pi[c] / weight;
            index[g] = static_cast<int>(classes.size());
            classes.push_back({Substitution<K>(pi, exchange), std::exp(sum_log_rate / weight)});
        }
        for (int s = 0; s < sites; ++s) site_class[s] = index[group[patterns.locus_id[s]]];
    }

public:
    LikelihoodSearch(Tree& tree, const Alignment& msa, const Patterns& patterns, const Substitution<K>& model,
                     const Mat<K>& exchange, const TerminalComposition<K>& composition,
                     double alpha, bool compact)
        : patterns(patterns), tree(tree), n(tree.leaves), sites(static_cast<int>(patterns.column.size())),
          directions(n + 3 * (static_cast<int>(tree.nodes.size()) - n)),
          slab(static_cast<size_t>(sites) * stride), work(static_cast<size_t>(n) * sites * K * R),
          compact(compact), multiple_loci(msa.loci.size() > 1),
          model(model), exchange(exchange), composition(composition),
          partials(compact ? 0 : static_cast<size_t>(2 * (n - 3)) * slab),
          half_partials(compact ? static_cast<size_t>(2 * (n - 3)) * slab : 0), offsets(directions) {
        configure_classes(msa);
        transitions.resize(static_cast<size_t>(directions) * transition_stride * classes.size());
        set_rates(alpha);
        for (int begin = 0, end = 0; begin < sites; begin = end) {
            const int locus = patterns.locus_id[begin];
            int columns = 0;
            while (end < sites && patterns.locus_id[end] == locus) columns += patterns.count[end++];
            if (columns >= 8) partitions.push_back({begin, end, columns});
        }
        if (partitions.size() < 3) {
            partitions.clear();
        } else {
            presence_words = (sites + 63) / 64;
            presence.resize(static_cast<size_t>(directions) * presence_words);
            #pragma omp parallel for schedule(static) if(work >= 160000)
            for (int i = 0; i < n; ++i) {
                auto* row = presence.data() + static_cast<size_t>(i) * presence_words;
                for (int s = 0; s < sites; ++s) {
                    if (observed(i, s) < K) row[s / 64] |= UINT64_C(1) << (s % 64);
                }
            }
        }
        if (multiple_loci)
            for (const auto& edge : edges())
                tree.set_length(edge.a, edge.b, std::clamp(edge.length * msa.distance_scale, shortest, longest));
    }

    void set_rates(double alpha) {
        rates = gamma_rates<R>(alpha);
        for (size_t cls = 0; cls < classes.size(); ++cls)
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < K; ++k)
                    eigen_rates[cls][r * K + k] = classes[cls].multiplier * rates[r] * classes[cls].substitution.lambda[k];
    }

    void run(const SearchOptions& options) {
        if (sites == 0 || n < 3) return;
        populate();
        for (int i = 0; i < options.length_rounds; ++i) {
            const double change = optimize_lengths(true, 8);
            if (options.trace) std::cerr << "length mean change " << change << '\n';
            populate();
        }
        const auto fitted = !multiple_loci
            ? fit_rate_distribution<K>(tree, patterns, model, composition, options.alpha)
            : RateFit{options.alpha, 1};
        double alpha = options.alpha;
        if (options.trace)
            std::cerr << "fitted alpha " << fitted.alpha << ", rate scale " << fitted.scale << '\n';
        if (fitted.alpha != options.alpha || fitted.scale != 1) {
            alpha = std::exp(0.68 * std::log(fitted.alpha) + 0.32 * std::log(options.alpha));
            set_rates(alpha);
            const double scale = std::pow(fitted.scale, 0.68);
            for (const auto& edge : edges())
                tree.set_length(edge.a, edge.b, std::clamp(edge.length * scale, shortest, longest));
            populate();
            optimize_lengths(true, 7);
            populate();
        }

        auto search = [&](int rounds, int pass_offset) {
            int quiet = 0;
            for (int i = 0; i < rounds; ++i) {
                const int moves = nni_round(7);
                if (options.trace) std::cerr << "NNI pass " << pass_offset + i + 1 << ", accepted " << moves << '\n';
                if (moves == 0 && ++quiet >= 2) break;
                if (moves > 0) {
                    quiet = 0;
                    populate();
                }
                const double change = optimize_lengths(true, 6);
                populate();
                if (moves == 0 && change < 0.001) break;
            }
        };

        const int preliminary = std::min(3, options.rounds);
        search(preliminary, 0);
        const auto optimized = !multiple_loci
            ? fit_model<K, R>(tree, patterns, model, exchange, composition, alpha)
            : ModelFit<K>{exchange, alpha, 1, 0};
        if (options.trace)
            std::cerr << "model fit alpha " << optimized.alpha << ", scale " << optimized.scale
                      << ", penalized log likelihood gain " << optimized.gain << '\n';
        if (optimized.gain > 0.10) {
            Mat<K> regularized = optimized.exchange;
            const double weight = K == 4 ? 0.42 : 0.88;
            for (int i = 0; i < K; ++i) {
                for (int j = 0; j < K; ++j) {
                    if (i != j) regularized[i * K + j] = exchange[i * K + j] *
                        std::pow(optimized.exchange[i * K + j] / exchange[i * K + j], weight);
                }
            }
            model = Substitution<K>(model.pi, regularized);
            classes[0].substitution = model;
            set_rates(alpha * std::pow(optimized.alpha / alpha, weight));
            const double scale = std::pow(optimized.scale, weight);
            for (const auto& edge : edges())
                tree.set_length(edge.a, edge.b, std::clamp(edge.length * scale, shortest, longest));
            populate();
            optimize_lengths(true, 7);
            populate();
        }
        search(options.rounds - preliminary, preliminary);
        if (std::getenv("RILL_CENTRAL_ONLY")) return;
        if (multiple_loci) {
            if (!partitions.empty() && !std::getenv("RILL_NO_SPR")) {
                const int moves = placement_round();
                if (options.trace) std::cerr << "partition placement pass, accepted " << moves << '\n';
                if (moves > 0) {
                    populate();
                    optimize_lengths(true, 6);
                }
            }
            return;
        }
        for (int i = 0; i < 2; ++i) {
            const int moves = quartet_round();
            if (options.trace) std::cerr << "quartet pass " << i + 1 << ", accepted " << moves << '\n';
            if (moves == 0) break;
            populate();
            optimize_lengths(true, 6);
            populate();
        }
        for (int i = 0; i < 2 && !std::getenv("RILL_NO_SPR"); ++i) {
            const int moves = placement_round();
            if (options.trace) std::cerr << "placement pass " << i + 1 << ", accepted " << moves << '\n';
            if (moves == 0) break;
            populate();
            optimize_lengths(true, 7);
            populate();
        }
        for (int i = 0; i < 2; ++i) {
            const int moves = quintet_round();
            if (options.trace) std::cerr << "quintet pass " << i + 1 << ", accepted " << moves << '\n';
            if (moves == 0) break;
            populate();
            optimize_lengths(true, 6);
        }
    }
};

inline Mat<4> dna_exchange(const Alignment& msa, const Tree& tree) {
    std::array<double, 16> count{};
    int comparisons = 0;
    for (int u = tree.leaves; u < static_cast<int>(tree.nodes.size()); ++u) {
        std::array<int, 3> leaves{};
        int found = 0;
        for (int k = 0; k < tree.nodes[u].degree; ++k) {
            const int v = tree.nodes[u].neighbor[k];
            if (v < tree.leaves) leaves[found++] = v;
        }
        if (found < 2) continue;
        for (int l = 1; l < found; ++l) {
            const auto& x = msa.state[leaves[0]];
            const auto& y = msa.state[leaves[l]];
            double match = 0, covered = 0;
            for (int s = 0; s < msa.sites; ++s) {
                if (x[s] >= 4 || y[s] >= 4) continue;
                ++covered;
                match += x[s] == y[s];
            }
            if (covered == 0) continue;
            const double identity = match / covered;
            const double weight = std::clamp((identity - 0.25) * 3.0, 0.05, 1.0);
            for (int s = 0; s < msa.sites; ++s) {
                const int a = x[s], b = y[s];
                if (a >= 4 || b >= 4) continue;
                count[a * 4 + b] += weight;
                count[b * 4 + a] += weight;
            }
            ++comparisons;
        }
    }

    Mat<4> exchange{};
    std::array<double, 4> pi{};
    double total = 0;
    for (int i = 0; i < 4; ++i) {
        pi[i] = 5 + std::accumulate(count.begin() + i * 4, count.begin() + i * 4 + 4, 0.0);
        total += pi[i];
    }
    for (auto& p : pi) p /= total;
    double mean = 0;
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            double rate = (count[i * 4 + j] + 2) / (pi[i] * pi[j]);
            exchange[i * 4 + j] = exchange[j * 4 + i] = rate;
            mean += rate / 6;
        }
    }
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            const bool ts = (i == 0 && j == 2) || (i == 1 && j == 3);
            const double prior = ts ? 1.55 : 0.725;
            double rate = std::clamp(exchange[i * 4 + j] / mean, 0.15, 4.0);
            const double reliability = std::min(0.9, comparisons / 20.0);
            rate = prior * (1 - reliability) + rate * reliability;
            exchange[i * 4 + j] = exchange[j * 4 + i] = rate;
        }
    }
    return exchange;
}

inline void refine_tree(Tree& tree, const Alignment& msa) {
    if (tree.leaves < 4 || std::getenv("RILL_DISTANCE_ONLY")) return;
    const size_t n = msa.names.size();
    const size_t states = msa.alphabet;
    const size_t sites = msa.sites;
    constexpr size_t memory_budget = UINT64_C(2600) * 1024 * 1024;
    SearchOptions options;
    options.trace = trace_enabled();
    options.alpha = states == 4 ? 2.0 : 0.9;
    if (const char* a = std::getenv("RILL_ALPHA")) options.alpha = std::clamp(std::stod(a), 0.08, 100.0);
    if (const char* r = std::getenv("RILL_ROUNDS")) options.rounds = std::clamp(std::stoi(r), 0, 100);
    const size_t rates = (n * states * sites <= 38000000 || (states == 4 && n * sites <= 17500000)) ? 4 : 2;
#if defined(__F16C__)
    const bool compact = 2 * n * states * sites * rates * sizeof(float) > size_t(1200) * 1024 * 1024 ||
                         std::getenv("RILL_HALF");
#else
    const bool compact = false;
#endif
    const size_t cell_bytes = compact ? sizeof(uint16_t) : sizeof(float);
    const size_t max_patterns = memory_budget / (2 * n * states * rates * cell_bytes);
    const Patterns patterns(msa, max_patterns);
    if (options.trace && msa.partitioned)
        for (const auto& locus : msa.loci)
            std::cerr << "locus " << locus.name << ' ' << locus.begin + 1 << ' ' << locus.end
                      << ", relative rate " << locus.relative_rate << '\n';
    if (options.trace)
        std::cerr << "patterns " << patterns.column.size() << ", rates " << rates
                  << ", alpha " << options.alpha << ", message bytes " << cell_bytes << '\n';
    if (msa.alphabet == 4) {
        const auto pi = alignment_frequencies<4>(msa);
        const auto exchange = dna_exchange(msa, tree);
        const Substitution<4> model(pi, exchange);
        const auto composition = fit_composition<4>(msa, pi, exchange);
        if (options.trace)
            std::cerr << "composition index " << composition.excess << ", adjusted "
                      << composition.emission.size() << " tips\n";
        if (rates == 4) LikelihoodSearch<4, 4>(tree, msa, patterns, model, exchange, composition, options.alpha, compact).run(options);
        else LikelihoodSearch<4, 2>(tree, msa, patterns, model, exchange, composition, options.alpha, compact).run(options);
    } else {
        const auto pi = alignment_frequencies<20>(msa);
        const auto exchange = protein_exchange();
        const Substitution<20> model(pi, exchange);
        const auto composition = fit_composition<20>(msa, pi, exchange);
        if (options.trace)
            std::cerr << "composition index " << composition.excess << ", adjusted "
                      << composition.emission.size() << " tips\n";
        if (rates == 4) LikelihoodSearch<20, 4>(tree, msa, patterns, model, exchange, composition, options.alpha, compact).run(options);
        else LikelihoodSearch<20, 2>(tree, msa, patterns, model, exchange, composition, options.alpha, compact).run(options);
    }
}

} // namespace phylo
