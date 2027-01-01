// rp core: axis-rule pavings, a data-chosen split axis per node (NOTES.md, Section 21): SparkDensityTree v0.2.0's
// l1mde/refined AxisRule (fit, choose, the noise gate and the aspect guard) on rp's root boxes. No DuckDB headers.
#pragma once

#include "rp_hist.hpp"

#include <unordered_map>
#include <vector>

namespace rp {

//! The fit's parameters: the aspect guard g >= 1 (no cell side more than 2^g times another after a data-chosen cut)
//! and the noise gate z2 (rho_0's axis kept unless (|a - b|_best - |a - b|_rho0)^2 > z2 c; 9 is three standard
//! deviations of one a - b at a flat node).
struct AxisRuleParams {
	int guard = 1;
	uint64_t noise = 9;
};

//! Bits per axis of a point's key (Lem-ARPStatistic's caps): enough for every cut a depth-D path can make on that
//! axis under the guard, A_j = min(D, floor((D + sum_i log2(w_j / w_i)) / d) + g + 1). Throws Error if their sum
//! passes 127 (keys are 128-bit with a marker bit: about D + d (g + 1) <= 127 on a cube).
std::vector<int> AxisKeyBits(const Paving &p, int guard);

//! x's key: its cell index along every axis at `bits[j]` bisections, by the midpoints rp uses (x >= mid goes right),
//! packed axis 0 first from bit 0, with a marker bit above them: a label of depth sum(bits), so keys count in a
//! CellCounts of that depth. False if x is outside the closed root box or NaN.
bool AxisKey(const Paving &p, const std::vector<int> &bits, const double *x, Label *key);

//! The fit's result: every node split (heap code, axis), the leaves holding points with their counts (left to right),
//! and the entries whose axis is not rho_0's, the rule a histogram stores.
struct AxisFit {
	std::vector<std::pair<Label, int>> entries;
	std::vector<Leaf> leaves;
	std::vector<std::pair<Label, int>> rule;
};

//! The rule fitted top-down from the keys' counts (AxisRule.fitFrom): a node is split iff it holds more than
//! `threshold` points and lies above depth D, along choose's axis. Throws Error if a cut needs a bit past a key's.
AxisFit FitAxisRule(const Paving &p, const std::vector<int> &bits, std::vector<Cell> keys, double threshold,
                    const AxisRuleParams &params, const Interrupted &interrupted = nullptr);

//! The depth-D cell holding x under a rule (entries off rho_0; rho_0, the first widest side of the node's own box,
//! everywhere else). With an empty rule the same as CellOf. False outside the root box or for NaN.
bool CellOfRule(const Paving &p, const std::unordered_map<Label, int, LabelHash> &rule, const double *x, double *work,
                Label *out);

} // namespace rp
