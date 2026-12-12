#include "common.hpp"
#include "distance.hpp"
#include "join.hpp"
#include "likelihood.hpp"
#include <omp.h>
#include <chrono>

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: run.sh msa.fasta out.nwk threads\n";
        return 2;
    }
    try {
        size_t parsed = 0;
        const std::string argument(argv[3]);
        const int threads = std::stoi(argument, &parsed);
        if (parsed != argument.size() || threads < 1) throw std::runtime_error("invalid thread count");
        omp_set_num_threads(std::min(threads, omp_get_num_procs()));
        omp_set_dynamic(0);
        const bool trace = phylo::trace_enabled();
        auto stage = std::chrono::steady_clock::now();
        auto elapsed = [&](const char* action) {
            const auto now = std::chrono::steady_clock::now();
            if (trace) std::cerr << action << ' ' << std::chrono::duration<double>(now - stage).count() << " s\n";
            stage = now;
        };
        auto alignment = phylo::read_fasta(argv[1]);
        elapsed("read alignment");
        auto distance = phylo::compute_distances(alignment);
        elapsed("compute distances");
        auto tree = phylo::neighbor_join(std::move(distance));
        elapsed("build guide");
        try {
            phylo::refine_tree(tree, alignment);
        } catch (const std::bad_alloc&) {
            if (trace) std::cerr << "retained the current tree after a refinement allocation failed\n";
        }
        elapsed("refine topology");
        phylo::write_tree(tree, alignment, argv[2]);
    } catch (const std::exception& error) {
        std::cerr << "RillPhylo: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
