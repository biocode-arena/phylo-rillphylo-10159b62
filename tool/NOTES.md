# RillPhylo 0.1.0

## Algorithm

RillPhylo first estimates distances from sites observed in both sequences. Its DNA distances correct mismatch fractions for saturation and composition. When the nucleotide compositions differ substantially, it also estimates a regularized paralinear distance from the joint nucleotide counts and blends the estimates according to their conditioning. Protein distances combine full-alphabet and Dayhoff-group mismatch frequencies calibrated against an LG rate model. When two taxa share no observed sites, the distance stage uses overlapping anchor taxa and row means to estimate a guide distance. Variances depend on divergence and overlap.

A BIONJ-style agglomeration constructs the guide tree. Larger guide searches use sorted distances and lower bounds to skip pairs that cannot improve the neighbor-joining criterion. The two distance matrices are released before likelihood refinement.

The likelihood stage uses directional Felsenstein pruning with a reversible DNA model or a 20-state protein model. It estimates DNA exchangeabilities from guide-tree neighbors and can refine them on a sampled likelihood objective. The protein fit starts from LG and considers WAG, DCMut-JTT and exchangeabilities intermediate between LG and equal exchangeabilities. Equilibrium frequencies are regularized toward a background distribution. Rate variation is integrated with two or four equal-mass gamma categories. For single alignments, a sample of columns informs the gamma shape and a conservative model refit. Strong taxon composition deviations can activate a terminal substitution channel. This channel allocates marginal composition changes preferentially to plausible exchanges while keeping each transition matrix stochastic.

The search first optimizes branch lengths and tests nearest-neighbor interchanges using cached directional likelihoods. For single alignments, it also reoptimizes the four flanking branches in selected local quartets and explores selected five-subtree rearrangements. Bounded subtree prune-and-regraft searches reuse the likelihood on the pruned backbone and optimize attachment lengths. Separate changes can be applied in one sweep. Exact site-pattern compression, OpenMP, vectorized residue comparisons and, on supported CPUs, compact likelihood-message storage reduce the working set and runtime.

With multiple loci, the guide uses a weighted average of distances normalized within each locus. The likelihood model links branch lengths proportionally, with relative rates and regularized equilibrium frequencies by locus or rate group. When three or more loci have usable patterns, topology changes compare soft locus-level likelihood votes. Each locus gives a bounded vote, and incomplete coverage of the local subtrees reduces its weight. The inference produces one topology and one set of branch lengths for the alignment.

## Workflow

1. `build.sh` compiles `main.cpp` and its C++17 headers with G++ and OpenMP. `run.sh <msa.fasta> <out.nwk> <threads>` invokes the executable with the requested CPU thread limit.
2. `common.hpp` parses the aligned FASTA and an optional `loci.tsv` next to it. It keeps the full FASTA label after each `>` and reads each locus name and its one-based inclusive start and end. `distance.hpp` estimates guide distances, variances and locus statistics. `join.hpp` assembles the guide tree.
3. `patterns.hpp` compresses repeated columns within each locus. `model.hpp` and `protein_parameters.hpp` define the substitution model and empirical parameters. `composition.hpp` estimates terminal composition channels. `rates.hpp` and `model_fit.hpp` sample the likelihood to calibrate model parameters.
4. `likelihood.hpp` fits branches and searches local rearrangements. `common.hpp` writes a single unrooted Newick tree, quoting labels when necessary. The scored workflow uses local inputs and has no package or network dependencies beyond the declared toolchain.

## References

- Gascuel, O. (1997). BIONJ, an improved version of the NJ algorithm based on a simple model of sequence data. Molecular Biology and Evolution 14, 685–695. [Paper](https://doi.org/10.1093/oxfordjournals.molbev.a025808)
- Simonsen, M., Mailund, T. and Pedersen, C. N. S. (2008). Rapid Neighbour-Joining. WABI 2008, 113–122. [Paper](https://doi.org/10.1007/978-3-540-87361-7_10)
- Lake, J. A. (1994). Reconstructing evolutionary trees from DNA and protein sequences using paralinear distances. PNAS 91, 1455–1459. [Paper](https://doi.org/10.1073/pnas.91.4.1455)
- Felsenstein, J. (1981). Evolutionary trees from DNA sequences, a maximum likelihood approach. Journal of Molecular Evolution 17, 368–376. [Paper](https://doi.org/10.1007/BF01734359)
- Yang, Z. (1994). Maximum likelihood phylogenetic estimation from DNA sequences with variable rates over sites, approximate methods. Journal of Molecular Evolution 39, 306–314. [Paper](https://doi.org/10.1007/BF00160154)
- Foster, P. G. (2004). Modeling compositional heterogeneity. Systematic Biology 53, 485–495. [Paper](https://doi.org/10.1080/10635150490445779)
- Le, S. Q. and Gascuel, O. (2008). An improved general amino acid replacement matrix. Molecular Biology and Evolution 25, 1307–1320. [Paper](https://doi.org/10.1093/molbev/msn067), [LG parameter table](https://giphy.pasteur.fr/empirical-models-of-amino-acid-substitution/)
- Whelan, S. and Goldman, N. (2001). A general empirical model of protein evolution derived from multiple protein families using a maximum-likelihood approach. Molecular Biology and Evolution 18, 691–699. [Paper](https://doi.org/10.1093/oxfordjournals.molbev.a003851), [WAG parameter table](https://giphy.pasteur.fr/empirical-models-of-amino-acid-substitution/WAG.dat)
- Jones, D. T., Taylor, W. R. and Thornton, J. M. (1992). The rapid generation of mutation data matrices from protein sequences. CABIOS 8, 275–282. Kosiol, C. and Goldman, N. (2005). Different versions of the Dayhoff rate matrix. Molecular Biology and Evolution 22, 193–199. [JTT paper](https://doi.org/10.1093/bioinformatics/8.3.275), [DCMut paper](https://doi.org/10.1093/molbev/msi005), [DCMut-JTT parameter table](https://giphy.pasteur.fr/empirical-models-of-amino-acid-substitution/DCMut-JTT.dat)
- Dayhoff, M. O., Schwartz, R. M. and Orcutt, B. C. (1978). A model of evolutionary change in proteins. Atlas of Protein Sequence and Structure 5, 345–352. The six-group recoding follows the grouping reproduced by Hernández and Ryan (2021). [Recoding groups](https://doi.org/10.1093/sysbio/syab026)
- Matsen, F. A., Kodner, R. B. and Armbrust, E. V. (2010). Linear-time likelihood-based phylogenetic placement onto a fixed reference tree. BMC Bioinformatics 11, 538. [Paper](https://doi.org/10.1186/1471-2105-11-538)
- Reasoning for proportional branch-length linkage across loci. Molecular Biology and Evolution 37, 1202–1214 (2020). [Paper](https://doi.org/10.1093/molbev/msz291)

## Development results

Only the supplied 60-taxon, 800-column DNA alignment and reference tree in `../dev/mini/` were used for quantitative accuracy checks. The partition smoke test used the four-protein, two-locus example supplied in the task. Warm inference runs included FASTA reading, guide construction, refinement where enabled, and writing the Newick output. Build time was measured separately with GNU time.

| Settings | Threads | Runs | True splits recovered | RF distance | Median elapsed | Median peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Distance guide only | 8 | 5 | 41/57 (71.93%) | 32 | 0.01 s | 4,184 KiB |
| Central-edge likelihood refinement | 8 | 5 | 54/57 (94.74%) | 6 | 0.13 s | 10,172 KiB |
| Default complete search | 8 | 5 | 54/57 (94.74%) | 6 | 0.33 s | 21,276 KiB |
| Complete search with compact messages forced | 8 | 5 | 54/57 (94.74%) | 6 | 0.27 s | 18,504 KiB |
| Default complete search | 1 | 3 | 54/57 (94.74%) | 6 | 1.44 s | 11,580 KiB |

Each repeat recovered the same number of splits for its settings. On the mini alignment, central-edge likelihood refinement recovered 13 more splits than the guide. The wider search used additional time and recovered the same splits. The default keeps the wider search for cases where central-edge moves can reach a local optimum.

The timed release build took 34.60 s and used 575,072 KiB peak RSS. The two-locus smoke test used one thread, took 0.04 s, preserved all four labels and returned `a,b | c,d`. Its trace recorded `p1` at positions 1–3 and `p2` at positions 4–6. An AddressSanitizer and UndefinedBehaviorSanitizer build also completed the mini and protein smoke runs without diagnostics. The mini result recovered 54 of 57 splits with that build. A test copy of the join code with the sorted-search thresholds lowered produced the same 57 guide splits as the ordinary scan on the mini alignment.

The local split checker compares sets of canonical nontrivial bipartitions and verifies that the tip-label set equals the reference tip-label set, with no duplicate tips. The supplied `../score.py` wrapper imports `nbb.phylo_rapid`, which was unavailable in this development environment. The ranked simulation scores, JGI focal quartet scores, empirical RF and group scores, and speed relative to reference executables were unmeasured. Those alignments, scored annotations and reference executables were unavailable. Scaling on thousands of taxa and the effectiveness of locus voting on discordant gene histories were also unmeasured because the supplied alignment is small and single-locus.

### Commands

Run from the writable workspace root. The split checker below was saved in `local_checks/splits.py`.

```bash
mkdir -p local_checks
/usr/bin/time -f 'build elapsed=%e user=%U maxrss_kib=%M' bash treebuild/build.sh
for mode in distance central full half; do
    case "$mode" in
        distance) settings=(RILL_DISTANCE_ONLY=1);;
        central) settings=(RILL_CENTRAL_ONLY=1);;
        full) settings=();;
        half) settings=(RILL_HALF=1);;
    esac
    for repeat in 1 2 3 4 5; do
        /usr/bin/time -f '%e %U %M' -o "local_checks/final-$mode-$repeat.time" \
            env "${settings[@]}" bash treebuild/run.sh ../dev/mini/msa.fasta "local_checks/final-$mode-$repeat.nwk" 8
    done
done
for repeat in 1 2 3; do
    /usr/bin/time -f '%e %U %M' -o "local_checks/final-one-$repeat.time" \
        bash treebuild/run.sh ../dev/mini/msa.fasta "local_checks/final-one-$repeat.nwk" 1
done
python3 local_checks/splits.py ../dev/mini/true.nwk local_checks/final-*.nwk
python3 - <<'PY'
from pathlib import Path
from statistics import median
for mode in ("distance", "central", "full", "half", "one"):
    rows = [list(map(float, p.read_text().split())) for p in Path("local_checks").glob(f"final-{mode}-*.time")]
    print(mode, len(rows), "elapsed, user, maxrss_kib medians", *(median(column) for column in zip(*rows)))
    print("elapsed values", [row[0] for row in rows])
PY
tmp=$(mktemp -d "$PWD/local_checks/two-locus-final.XXXXXX")
printf '>a\nMDKLWQ\n>b\nMEKLWQ\n>c\nFHNIYA\n>d\nFHNVYA\n' > "$tmp/msa.fasta"
printf 'locus\tstart\tend\np1\t1\t3\np2\t4\t6\n' > "$tmp/loci.tsv"
RILL_TRACE=1 /usr/bin/time -f 'two-locus elapsed=%e user=%U maxrss_kib=%M' bash treebuild/run.sh "$tmp/msa.fasta" "$tmp/out.nwk" 1
printf '((a,b),(c,d));\n' > "$tmp/expected.nwk"
python3 local_checks/splits.py "$tmp/expected.nwk" "$tmp/out.nwk"

g++ -std=c++17 -O1 -g1 -fno-omit-frame-pointer -fopenmp -fsanitize=address,undefined \
    -fno-sanitize-recover=all treebuild/main.cpp -o local_checks/rillphylo-sanitize
local_checks/rillphylo-sanitize ../dev/mini/msa.fasta local_checks/mini-sanitize.nwk 1
local_checks/rillphylo-sanitize "$tmp/msa.fasta" "$tmp/sanitize.nwk" 1
python3 local_checks/splits.py ../dev/mini/true.nwk local_checks/mini-sanitize.nwk
```

### Sorted join check

The lowered thresholds apply only to the test copy in `local_checks`.

```bash
sed -e 's/n >= 720 \&\& n <= 18000/n >= 4/' -e 's/m >= 180/m >= 4/g' \
    -e 's/m > 180/m > 4/g' treebuild/join.hpp > local_checks/join-ranked.hpp
cat > local_checks/check-ranked.cpp <<'EOF'
#include "distance.hpp"
#include "join-ranked.hpp"

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    auto msa = phylo::read_fasta(argv[1]);
    auto matrix = phylo::compute_distances(msa);
    const auto tree = phylo::neighbor_join(std::move(matrix));
    phylo::write_tree(tree, msa, argv[2]);
}
EOF
g++ -std=c++17 -O2 -fopenmp -I treebuild local_checks/check-ranked.cpp -o local_checks/check-ranked
OMP_NUM_THREADS=8 local_checks/check-ranked ../dev/mini/msa.fasta local_checks/mini-ranked.nwk
python3 local_checks/splits.py local_checks/final-distance-1.nwk local_checks/mini-ranked.nwk
```

### Local split checker


```python
import re
import sys
from pathlib import Path

TOKEN = re.compile(r"\s*('(?:[^']|'')*'|[^\s(),:;]+|[(),:;])")

def splits(path):
    tokens = [m[1] for m in TOKEN.finditer(Path(path).read_text())]
    i = 0
    edges = []
    names = []

    def subtree():
        nonlocal i
        if tokens[i] == "(":
            i += 1
            clade = set()
            while True:
                clade |= subtree()
                if tokens[i] == ")":
                    i += 1
                    break
                assert tokens[i] == ","
                i += 1
            if tokens[i] not in (":", ",", ")", ";"):
                i += 1
        else:
            label = tokens[i]
            if label.startswith("'"):
                label = label[1:-1].replace("''", "'")
            names.append(label)
            clade = {label}
            i += 1
        if tokens[i] == ":":
            float(tokens[i + 1])
            i += 2
        edges.append(clade)
        return clade

    leaves = subtree()
    assert tokens[i:] == [";"], tokens[i:]
    assert len(leaves) == len(names), "duplicate labels"

    def canonical(clade):
        a = tuple(sorted(clade))
        b = tuple(sorted(leaves - clade))
        return min(a, b, key=lambda k: (len(k), k))

    return leaves, {canonical(e) for e in edges if 2 <= len(e) <= len(leaves) - 2}

truth_leaves, truth = splits(sys.argv[1])
for file in sys.argv[2:]:
    leaves, inferred = splits(file)
    assert leaves == truth_leaves, (leaves - truth_leaves, truth_leaves - leaves)
    hits = len(inferred & truth)
    print(f"{file}: {len(leaves)} taxa, {hits}/{len(truth)} recall = {hits/len(truth):.6f}, RF = {len(truth ^ inferred)}")
```

## Limits

Both declared profiles run on the CPU. The supplied build enables the build host's instruction set with `-march=native`. Guide distances require quadratic memory in the number of taxa. Sorted bounds accelerate many joins and leave a cubic worst case. Refinement can sample columns when the directional likelihoods would exceed its 2.6 GiB message budget. Model-fitting and local rearrangement searches use capped samples or candidate sets. The total memory includes additional distance, transition and worker buffers.

The input is an aligned, plain-text FASTA with unique labels. Sequence type is inferred from the residue alphabet. A protein alignment whose letters all belong to the IUPAC nucleotide alphabet is ambiguous under that rule. Gaps and ambiguous residues are treated as unknown observations. Terminal composition channels address some forms of lineage heterogeneity. The model remains susceptible to composition changes on internal branches, saturation, sparse overlap and strongly conflicting loci. Low-information relationships can be resolved by the guide or by small likelihood differences, and output branch lengths are estimates under the fitted models.
