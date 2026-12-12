#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
#include <utility>

namespace phylo {

struct Locus {
    std::string name;
    int begin;
    int end;
    double relative_rate = 1;
    std::array<double, 20> frequencies{};
};

struct Alignment {
    std::vector<std::string> names;
    std::vector<std::vector<uint8_t>> state;
    std::vector<Locus> loci;
    int sites = 0;
    int alphabet = 0;
    bool partitioned = false;
    double distance_scale = 1;
};

inline std::vector<Locus> read_loci(const std::string& fasta, int sites, bool& partitioned) {
    const auto slash = fasta.find_last_of('/');
    const std::string path = (slash == std::string::npos ? "" : fasta.substr(0, slash + 1)) + "loci.tsv";
    std::ifstream file(path);
    if (!file) return {{"alignment", 0, sites}};
    partitioned = true;
    std::string line;
    if (!std::getline(file, line)) throw std::runtime_error("empty loci.tsv");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "locus\tstart\tend") throw std::runtime_error("invalid loci.tsv header");

    std::vector<Locus> loci;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto a = line.find('\t');
        const auto b = a == std::string::npos ? a : line.find('\t', a + 1);
        if (a == 0 || b == std::string::npos || line.find('\t', b + 1) != std::string::npos)
            throw std::runtime_error("expected locus, start and end in loci.tsv");
        const auto start = line.substr(a + 1, b - a - 1);
        const auto end = line.substr(b + 1);
        size_t read_start = 0, read_end = 0;
        const long first = std::stol(start, &read_start);
        const long last = std::stol(end, &read_end);
        if (read_start != start.size() || read_end != end.size() || first < 1 ||
                last < first || last > sites)
            throw std::runtime_error("invalid boundaries for locus " + line.substr(0, a));
        loci.push_back({line.substr(0, a), static_cast<int>(first - 1), static_cast<int>(last)});
    }
    if (loci.empty()) throw std::runtime_error("no loci in loci.tsv");
    std::vector<size_t> by_start(loci.size());
    std::iota(by_start.begin(), by_start.end(), 0);
    std::sort(by_start.begin(), by_start.end(), [&](size_t a, size_t b) {
        return loci[a].begin < loci[b].begin;
    });
    int end = 0;
    for (const size_t i : by_start) {
        const int first = loci[i].begin, last = loci[i].end;
        if (first < end) throw std::runtime_error("overlapping locus " + loci[i].name);
        if (end < first) loci.push_back({"unassigned columns " + std::to_string(end + 1), end, first});
        end = last;
    }
    if (end < sites) loci.push_back({"unassigned columns " + std::to_string(end + 1), end, sites});
    return loci;
}

inline Alignment read_fasta(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read FASTA " + path);
    Alignment msa;
    std::vector<std::string> seq;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty() && line.front() == '>') {
            msa.names.push_back(line.substr(1));
            seq.emplace_back();
            if (msa.names.back().empty()) throw std::runtime_error("empty FASTA label");
        } else {
            for (const unsigned char c : line) {
                if (std::isspace(c)) continue;
                if (seq.empty()) throw std::runtime_error("sequence before first FASTA label");
                seq.back().push_back(std::toupper(c));
            }
        }
    }
    if (seq.empty() || seq.front().empty()) throw std::runtime_error("empty alignment");
    std::unordered_set<std::string_view> names;
    names.reserve(msa.names.size());
    for (const auto& label : msa.names)
        if (!names.emplace(label).second) throw std::runtime_error("duplicate FASTA label " + label);
    if (seq.front().size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("alignment too long");
    msa.sites = static_cast<int>(seq.front().size());
    std::array<uint64_t, 256> counts{};
    for (const auto& row : seq) {
        if (row.size() != static_cast<size_t>(msa.sites)) throw std::runtime_error("unaligned sequences");
        for (const unsigned char c : row) counts[c]++;
    }
    const std::string protein = "ARNDCQEGHILKMFPSTWYV";
    const std::string dna = "ACGT";
    // Only letters outside the IUPAC nucleotide alphabet establish a protein alphabet.
    uint64_t protein_only = 0;
    for (const unsigned char c : std::string("EFIJLOPQZ")) protein_only += counts[c];
    const bool is_protein = protein_only > 0;
    msa.alphabet = is_protein ? 20 : 4;
    std::array<uint8_t, 256> codes;
    codes.fill(255);
    const auto& symbols = is_protein ? protein : dna;
    for (int i = 0; i < msa.alphabet; ++i) codes[static_cast<uint8_t>(symbols[i])] = i;
    if (!is_protein) codes['U'] = codes['T'];
    msa.state.resize(seq.size());
    for (size_t i = 0; i < seq.size(); ++i) {
        auto& row = msa.state[i];
        row.resize(msa.sites);
        for (int s = 0; s < msa.sites; ++s) row[s] = codes[static_cast<uint8_t>(seq[i][s])];
        std::string().swap(seq[i]);
    }
    msa.loci = read_loci(path, msa.sites, msa.partitioned);
    return msa;
}

class Tree {
public:
    struct Node {
        std::array<int, 3> neighbor{-1, -1, -1};
        std::array<float, 3> length{};
        int degree = 0;
    };

    int leaves;
    std::vector<Node> nodes;

    explicit Tree(int n) : leaves(n), nodes(n) { nodes.reserve(2 * n); }

    int add_node() {
        nodes.emplace_back();
        return static_cast<int>(nodes.size()) - 1;
    }

    int slot(int a, int b) const {
        const auto& node = nodes[a];
        for (int i = 0; i < node.degree; ++i)
            if (node.neighbor[i] == b) return i;
        throw std::logic_error("invalid tree edge");
    }

    void connect(int a, int b, float length) {
        auto& x = nodes[a];
        auto& y = nodes[b];
        if (x.degree >= 3 || y.degree >= 3) throw std::logic_error("invalid node degree");
        x.neighbor[x.degree] = b;
        x.length[x.degree++] = length;
        y.neighbor[y.degree] = a;
        y.length[y.degree++] = length;
    }

    void set_length(int a, int b, float length) {
        nodes[a].length[slot(a, b)] = length;
        nodes[b].length[slot(b, a)] = length;
    }

    void disconnect(int a, int b) {
        for (int i = 0; i < 2; ++i) {
            auto& node = nodes[a];
            const int index = slot(a, b);
            --node.degree;
            node.neighbor[index] = node.neighbor[node.degree];
            node.length[index] = node.length[node.degree];
            node.neighbor[node.degree] = -1;
            std::swap(a, b);
        }
    }

    void exchange(int a, int x, int b, int y) {
        const int ax = slot(a, x);
        const int xa = slot(x, a);
        const int by = slot(b, y);
        const int yb = slot(y, b);
        nodes[a].neighbor[ax] = y;
        nodes[x].neighbor[xa] = b;
        nodes[b].neighbor[by] = x;
        nodes[y].neighbor[yb] = a;
        std::swap(nodes[a].length[ax], nodes[b].length[by]);
    }
};

inline void newick_label(std::ostream& os, const std::string& name) {
    const auto safe = [](unsigned char c) { return std::isalnum(c) || c == '-' || c == '.'; };
    if (std::all_of(name.begin(), name.end(), safe)) {
        os << name;
        return;
    }
    os << '\'';
    for (const char c : name) {
        os << c;
        if (c == '\'') os << c;
    }
    os << '\'';
}

inline void write_tree(const Tree& tree, const Alignment& msa, const std::string& path) {
    std::ofstream os(path);
    if (!os) throw std::runtime_error("cannot write " + path);
    os << std::setprecision(7);
    const int n = tree.leaves;
    if (n == 1) {
        newick_label(os, msa.names[0]);
    } else if (n == 2) {
        os << '(';
        newick_label(os, msa.names[0]);
        os << ':' << tree.nodes[0].length[0] * 0.5f << ',';
        newick_label(os, msa.names[1]);
        os << ':' << tree.nodes[1].length[0] * 0.5f << ')';
    } else {
        struct Frame { int node, parent, next; float length; };
        std::vector<Frame> stack{{n, -1, 0, 0}};
        os << '(';
        while (!stack.empty()) {
            auto& f = stack.back();
            const auto& node = tree.nodes[f.node];
            if (f.node < n) {
                newick_label(os, msa.names[f.node]);
            } else {
                int used = 0;
                for (int i = 0; i < f.next; ++i) used += node.neighbor[i] != f.parent;
                while (f.next < node.degree && node.neighbor[f.next] == f.parent) ++f.next;
                if (f.next < node.degree) {
                    if (used > 0) os << ',';
                    const int i = f.next++;
                    const int child = node.neighbor[i];
                    if (child >= n) os << '(';
                    stack.push_back({child, f.node, 0, node.length[i]});
                    continue;
                }
                os << ')';
            }
            if (f.parent >= 0) os << ':' << std::max(0.0f, f.length);
            stack.pop_back();
        }
    }
    os << ";\n";
    if (!os) throw std::runtime_error("failed writing " + path);
}

struct PairMatrices {
    size_t size;
    std::vector<float> distance;
    std::vector<float> variance;

    explicit PairMatrices(size_t n) : size(n), distance(n * n), variance(n * n) {}
    float* d(int i) { return distance.data() + static_cast<size_t>(i) * size; }
    float* v(int i) { return variance.data() + static_cast<size_t>(i) * size; }
};

inline std::vector<int> tree_order(const Tree& tree, int root, std::vector<int>& parent) {
    parent.assign(tree.nodes.size(), -1);
    std::vector<int> order{root};
    order.reserve(tree.nodes.size());
    for (size_t i = 0; i < order.size(); ++i) {
        const int v = order[i];
        const auto& node = tree.nodes[v];
        for (int k = 0; k < node.degree; ++k) {
            const int u = node.neighbor[k];
            if (u == parent[v]) continue;
            parent[u] = v;
            order.push_back(u);
        }
    }
    return order;
}

} // namespace phylo
