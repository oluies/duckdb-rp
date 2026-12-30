// rp core: the minimum distance estimate (MDE) on the coarsening path, SparkDensityTree's getMDE (NOTES.md,
// Section 20), the algorithm notebooks/sparkdensitytree_examples.py ran in Python. No DuckDB headers.
#pragma once

#include "rp_coarsen.hpp"

#include <vector>

namespace rp {

//! The leaves after each of `steps` merges of `path`, replayed once (steps in any order; the result in theirs).
//! Interrupted is asked every 4096 merges.
std::vector<std::vector<Leaf>> LeavesAt(const Histogram &h, const std::vector<PathStep> &path,
                                        const std::vector<size_t> &steps, const Interrupted &interrupted = nullptr);

//! The validation sample: its depth-D cells (on h's root box and depth) and every validation point, those outside
//! the box included (the denominator of the empirical measure).
struct Validation {
	std::vector<Cell> cells;
	uint64_t n = 0;
};

//! One mdeStep's scores: for the states `steps` of the path, Delta_t = the largest, over ordered pairs (i, j) of
//! distinct candidates, of |integral of f_t over {f_i > f_j} - the validation share of {f_i > f_j}|, computed on the
//! atoms of the candidates' leaves (their common refinement).
std::vector<double> MdeDeltas(const Histogram &h, const std::vector<PathStep> &path, const std::vector<size_t> &steps,
                              const Validation &validation, const Interrupted &interrupted = nullptr);

//! For tests: each candidate's density integrated over the atoms MdeDeltas scores, which must equal its integral
//! over its own leaves (no atom of real volume left out).
std::vector<double> MdeAtomIntegrals(const Histogram &h, const std::vector<PathStep> &path,
                                     const std::vector<size_t> &steps, const Validation &validation);

//! The chosen state: `step` on the path, and whether it was the finest (getMDE's warning: a larger starting
//! histogram may be better).
struct MdeChoice {
	size_t step = 0;
	bool at_finest = false;
};

//! getMDE: k states spaced along the path, the best kept, zooming in until it and the next finer candidate differ
//! by at most k/2 leaves (then once more with 2 * difference + 1 states). k >= 4 and h must have at least k leaves
//! (SparkDensityTree CHANGES-2026, fix 2: getMDE never ends for k <= 3). Throws Error.
MdeChoice SelectMde(const Histogram &h, const std::vector<PathStep> &path, const Validation &validation, int k,
                    const Interrupted &interrupted = nullptr);

} // namespace rp
