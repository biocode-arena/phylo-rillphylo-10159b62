#pragma once

#include "common.hpp"

namespace phylo {

inline Tree neighbor_join(PairMatrices matrix) {
    const int n = static_cast<int>(matrix.size);
    Tree tree(n);
    if (n == 1) return tree;
    if (n == 2) {
        tree.connect(0, 1, matrix.d(0)[1]);
        return tree;
    }

    std::vector<int> nodes(n);
    std::iota(nodes.begin(), nodes.end(), 0);
    std::vector<double> row_sum(n), var_sum(n);
    for (int i = 0; i < n; ++i) {
        row_sum[i] = std::accumulate(matrix.d(i), matrix.d(i) + n, 0.0);
        var_sum[i] = std::accumulate(matrix.v(i), matrix.v(i) + n, 0.0);
    }
    struct RankedNeighbor {
        float distance;
        int node;
    };
    auto by_distance = [](const RankedNeighbor& a, const RankedNeighbor& b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.node < b.node;
    };
    const bool use_rank = n >= 720 && n <= 18000;
    std::vector<std::vector<RankedNeighbor>> ranked(use_rank ? 2 * n : 0);
    std::vector<int> active_slot(use_rank ? 2 * n : 0, -1);
    if (use_rank) {
        #pragma omp parallel for schedule(dynamic, 16)
        for (int i = 0; i < n; ++i) {
            auto& row = ranked[i];
            row.reserve(i);
            const float* distances = matrix.d(i);
            for (int j = 0; j < i; ++j) row.push_back({distances[j], j});
            std::sort(row.begin(), row.end(), by_distance);
            active_slot[i] = i;
        }
    }

    std::vector<float> offset(n);
    for (int m = n; m > 3; --m) {
        const double r = 1.0 / (m - 2);
        float max_offset = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < m; ++i) {
            offset[i] = static_cast<float>(r * row_sum[i]);
            max_offset = std::max(max_offset, offset[i]);
        }
        float best = std::numeric_limits<float>::infinity();
        int a = 0, b = 1;
        if (use_rank && m >= 180) {
            for (int i = 0; i < m; ++i) {
                auto& row = ranked[nodes[i]];
                float bound = best + offset[i] + max_offset;
                size_t dead = 0;
                for (const auto& neighbor : row) {
                    if (neighbor.distance > bound + 3e-6f * (1 + std::abs(bound))) break;
                    const int j = active_slot[neighbor.node];
                    if (j < 0) {
                        ++dead;
                        continue;
                    }
                    const float score = (neighbor.distance - offset[j]) - offset[i];
                    if (score < best) {
                        best = score;
                        bound = best + offset[i] + max_offset;
                        a = std::min(i, j);
                        b = std::max(i, j);
                    }
                }
                if (dead >= 30 && 8 * dead >= row.size()) {
                    row.erase(std::remove_if(row.begin(), row.end(), [&](const RankedNeighbor& v) {
                        return active_slot[v.node] < 0;
                    }), row.end());
                }
            }
        } else {
            for (int i = 0; i < m - 1; ++i) {
                const float* row = matrix.d(i);
                float best_row = std::numeric_limits<float>::infinity();
                #pragma omp simd reduction(min:best_row)
                for (int j = i + 1; j < m; ++j) best_row = std::min(best_row, row[j] - offset[j]);
                const float score = best_row - offset[i];
                if (score < best) {
                    best = score;
                    a = i;
                    for (int j = i + 1; j < m; ++j) {
                        if (row[j] - offset[j] == best_row) {
                            b = j;
                            break;
                        }
                    }
                }
            }
        }

        const float ab = matrix.d(a)[b];
        const float vab = matrix.v(a)[b];
        const double len_a = 0.5 * (ab + r * (row_sum[a] - row_sum[b]));
        const double len_b = ab - len_a;
        const double mix = vab > 1e-7 ? std::clamp(
            0.5 + 0.5 * r * (var_sum[b] - var_sum[a]) / vab, 0.0, 1.0) : 0.5;
        const int internal = tree.add_node();
        tree.connect(internal, nodes[a], std::max(0.0, len_a));
        tree.connect(internal, nodes[b], std::max(0.0, len_b));
        if (use_rank && m >= 180) {
            active_slot[nodes[a]] = active_slot[nodes[b]] = -1;
            std::vector<RankedNeighbor>().swap(ranked[nodes[a]]);
            std::vector<RankedNeighbor>().swap(ranked[nodes[b]]);
            active_slot[internal] = a;
            if (m > 180) ranked[internal].reserve(m - 2);
        }
        nodes[a] = internal;

        double new_sum = 0, new_var_sum = 0;
        for (int i = 0; i < m; ++i) {
            if (i == a || i == b) continue;
            const double da = matrix.d(a)[i], db = matrix.d(b)[i];
            const double va = matrix.v(a)[i], vb = matrix.v(b)[i];
            const float du = mix * (da - len_a) + (1 - mix) * (db - len_b);
            const float vu = std::max(1e-8, mix * va + (1 - mix) * vb - mix * (1 - mix) * vab);
            row_sum[i] += du - da - db;
            var_sum[i] += vu - va - vb;
            new_sum += du;
            new_var_sum += vu;
            matrix.d(a)[i] = matrix.d(i)[a] = du;
            matrix.v(a)[i] = matrix.v(i)[a] = vu;
            if (use_rank && m > 180) ranked[internal].push_back({du, nodes[i]});
        }
        if (use_rank && m > 180) std::sort(ranked[internal].begin(), ranked[internal].end(), by_distance);
        row_sum[a] = new_sum;
        var_sum[a] = new_var_sum;

        const int last = m - 1;
        if (b != last) {
            for (int i = 0; i < last; ++i) {
                if (i == b) continue;
                matrix.d(i)[b] = matrix.d(b)[i] = matrix.d(last)[i];
                matrix.v(i)[b] = matrix.v(b)[i] = matrix.v(last)[i];
            }
            row_sum[b] = row_sum[last];
            var_sum[b] = var_sum[last];
            nodes[b] = nodes[last];
            if (use_rank && m > 180) active_slot[nodes[b]] = b;
        }
    }

    const int center = tree.add_node();
    for (int i = 0; i < 3; ++i) {
        const int a = (i + 1) % 3, b = (i + 2) % 3;
        const float length = 0.5f * (matrix.d(i)[a] + matrix.d(i)[b] - matrix.d(a)[b]);
        tree.connect(center, nodes[i], std::max(0.0f, length));
    }
    return tree;
}

} // namespace phylo
