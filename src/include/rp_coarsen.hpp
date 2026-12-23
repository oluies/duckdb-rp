// rp core: the coarsening path (reference Histogram.backtrackWithNodes; paper Algorithm "Backtracking from an
// intermediate SRP") and model selection (NOTES.md, Sections 5-6). No DuckDB headers.
#pragma once

#include "rp_hist.hpp"

#include <vector>

namespace rp {

//! One state on the path: the histogram after `step` merges.
struct PathStep {
	int64_t step;
	int64_t n_leaves; //!< non-empty leaves (the reference's m)
	double loglik;    //!< sum over leaves of c log(c / (n v))
	double penalty;   //!< n_leaves / tau
	double loocv;     //!< sum of (c/n)^2 / v - 2 c (c-1) / (v (n-1) n); NaN when n < 2
	Label merged;     //!< the parent merged to reach this step (the root label 1 at step 0, unused)
};

//! The path from h's leaves to the root: repeatedly merges the cherry (a parent all of whose current leaves are
//! its children) of least priority, ties to the leftmost (its leftmost depth-D cell, then its label; NOTES.md
//! Section 15); priority is SEB: count, SPC: (1 - c/n) 2^-depth.
//! Step 0 is h itself; the last step is the root alone. Interrupted is asked once per merge.
std::vector<PathStep> CoarseningPath(const Histogram &h, double tau, const Interrupted &interrupted = nullptr);

enum class SelectMethod { LOOCV, PENALISED };
//! "loocv" or "penalised" (also "penalized", "pl"); throws Error otherwise.
SelectMethod ParseSelectMethod(const std::string &name);

//! The step chosen on the path: least LOO-CV score, or greatest loglik - penalty; the earliest step on ties.
size_t SelectStep(const std::vector<PathStep> &path, SelectMethod method);

//! h coarsened to its best state on the path, computed in two streaming passes (O(leaves) memory, no path kept).
//! Same result as CoarsenTo(h, path, SelectStep(path, method)).
Histogram SelectHistogram(const Histogram &h, SelectMethod method, double tau,
                          const Interrupted &interrupted = nullptr);

//! h coarsened by the first `steps` merges of `path` (cells unchanged, leaves replaced).
Histogram CoarsenTo(const Histogram &h, const std::vector<PathStep> &path, size_t steps);

} // namespace rp
