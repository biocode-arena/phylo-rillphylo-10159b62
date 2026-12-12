#pragma once

#include "common.hpp"
#include <unordered_map>

namespace phylo {

struct Patterns {
    std::vector<int> column;
    std::vector<int> count;
    std::vector<int> locus_id;
    std::vector<uint8_t> taxon_major;

    explicit Patterns(const Alignment& msa, size_t max_patterns = std::numeric_limits<size_t>::max()) {
        std::vector<int> original_columns;
        std::vector<int> loci;
        for (size_t l = 0; l < msa.loci.size(); ++l) {
            const auto& locus = msa.loci[l];
            for (int s = locus.begin; s < locus.end; ++s) {
                original_columns.push_back(s);
                loci.push_back(static_cast<int>(l));
            }
        }
        if (max_patterns == 0 || original_columns.empty()) return;
        const size_t sample = std::min(max_patterns, original_columns.size());
        std::unordered_multimap<uint64_t, int> by_hash;
        by_hash.reserve(sample);
        for (size_t i = 0; i < sample; ++i) {
            const size_t index = (i * original_columns.size() + original_columns.size() / 2) / sample;
            const int s = original_columns[index];
            const int locus = loci[index];
            uint64_t h = static_cast<uint64_t>(locus);
            int known = 0;
            for (const auto& row : msa.state) {
                const uint8_t x = row[s];
                h = (h ^ x) * UINT64_C(1099511628211);
                known += x < msa.alphabet;
            }
            if (known < 2) continue;
            const auto range = by_hash.equal_range(h);
            int match = -1;
            for (auto it = range.first; it != range.second; ++it) {
                const int k = it->second;
                if (locus != locus_id[k]) continue;
                const int other_s = column[k];
                if (std::all_of(msa.state.begin(), msa.state.end(),
                                [=](const auto& row) { return row[s] == row[other_s]; })) {
                    match = k;
                    break;
                }
            }
            if (match >= 0) {
                ++count[match];
            } else {
                by_hash.emplace(h, static_cast<int>(column.size()));
                column.push_back(s);
                count.push_back(1);
                locus_id.push_back(locus);
            }
        }
        taxon_major.resize(msa.names.size() * column.size());
        const int n = static_cast<int>(msa.state.size());
        #pragma omp parallel for schedule(static) if(n * column.size() >= 100000)
        for (int i = 0; i < n; ++i)
            for (size_t s = 0; s < column.size(); ++s)
                taxon_major[i * column.size() + s] = msa.state[i][column[s]];
    }
};

} // namespace phylo
