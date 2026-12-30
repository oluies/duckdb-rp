// The minimum distance estimate on the coarsening path (NOTES.md, Section 20): SparkDensityTree's getMDE and
// mdeStep, as notebooks/sparkdensitytree_examples.py ported them (mde_step, get_mde, atoms, scheffe_deltas).
#include "rp_mde.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <queue>
#include <tuple>

namespace rp {

namespace {

//! Asks `interrupted` every 4096 items of a loop (and on the first).
void Every4096(const Interrupted &interrupted, size_t i) {
	if ((i & 4095u) == 0 && interrupted && interrupted()) {
		throw InterruptedError();
	}
}

//! The candidates' nested leaves split into atoms: each family node minus its family children. dens is atoms x k
//! (row-major), each candidate's density on each atom (0 where it has no leaf), w each atom's validation share.
struct Atoms {
	size_t k = 0;
	std::vector<double> vol, dens, w;
};

//! One family node in tree order: a label and, for the candidates whose leaf it is, their densities there.
struct Node {
	Label label;
	Label start; //!< its leftmost depth-D cell
	int depth;
	std::vector<std::pair<size_t, double>> owners;
};

//! Whether node `p` contains `a` (or is it): the family is nested, so a node lies inside or outside each other.
bool Contains(const Node &p, const Node &a) {
	return p.depth <= a.depth && a.label.Ancestor(a.depth - p.depth) == p.label;
}

bool Contains(const Node &p, const Label &cell, int cell_depth) {
	return p.depth <= cell_depth && cell.Ancestor(cell_depth - p.depth) == p.label;
}

//! The candidates' leaves merged in tree order (by leftmost cell, then ancestor first), each label once. Each
//! candidate's leaves are already left to right and disjoint, so a k-way merge needs no hash map or full sort.
std::vector<Node> Family(const Histogram &h, const std::vector<std::vector<Leaf>> &cands,
                         const Interrupted &interrupted) {
	const int D = h.paving.depth;
	using Head = std::tuple<Label, int, size_t, size_t>; // start, depth, candidate, index
	std::priority_queue<Head, std::vector<Head>, std::greater<Head>> heads;
	auto push = [&](size_t t, size_t i) {
		if (i < cands[t].size()) {
			const Label &l = cands[t][i].label;
			heads.emplace(l.Shl(D - l.Depth()), l.Depth(), t, i);
		}
	};
	for (size_t t = 0; t < cands.size(); t++) {
		push(t, 0);
	}
	std::vector<Node> out;
	for (size_t n = 0; !heads.empty(); n++) {
		Every4096(interrupted, n);
		const auto [start, depth, t, i] = heads.top();
		heads.pop();
		const Leaf &leaf = cands[t][i];
		if (out.empty() || !(out.back().label == leaf.label)) {
			out.push_back(Node {leaf.label, start, depth, {}});
		}
		out.back().owners.emplace_back(t, h.Density(leaf));
		push(t, i + 1);
	}
	return out;
}

//! Pops the open nodes that do not contain `inner`; the top left is its deepest ancestor in the family.
template <class INNER>
void PopTo(const std::vector<Node> &nodes, std::vector<size_t> &open, const INNER &inner) {
	while (!open.empty() && !inner(nodes[open.back()])) {
		open.pop_back();
	}
}

//! One sweep in tree order with the stack of open ancestors: a node inherits its parent's densities (each
//! candidate's leaf at or above the parent is also above it), then its own candidates' replace them, and its
//! volume leaves the parent's atom. dens is nodes x k, rem each node's remaining volume.
void SweepDensities(const Histogram &h, const std::vector<Node> &nodes, size_t k, std::vector<double> &dens,
                    std::vector<double> &rem, const Interrupted &interrupted) {
	const size_t m = nodes.size();
	dens.assign(m * k, 0.0);
	rem.assign(m, 0.0);
	std::vector<size_t> open;
	for (size_t a = 0; a < m; a++) {
		Every4096(interrupted, a);
		PopTo(nodes, open, [&](const Node &p) { return Contains(p, nodes[a]); });
		rem[a] = h.paving.VolumeAt(nodes[a].depth);
		if (!open.empty()) {
			const size_t parent = open.back();
			std::copy(dens.begin() + int64_t(parent * k), dens.begin() + int64_t((parent + 1) * k),
			          dens.begin() + int64_t(a * k));
			rem[parent] -= rem[a];
		}
		for (const auto &o : nodes[a].owners) {
			dens[a * k + o.first] = o.second;
		}
		open.push_back(a);
	}
}

//! The validation cells, sorted left to right, walked with the family: a cell's atom is the deepest node holding
//! it, the top of the stack of nodes started at or before it once those not holding it are popped. Cells outside
//! every leaf count only in the denominator.
std::vector<double> ValidationCounts(const Histogram &h, const std::vector<Node> &nodes, const Validation &validation,
                                     const Interrupted &interrupted) {
	std::vector<double> w(nodes.size(), 0.0);
	std::vector<size_t> open;
	size_t next = 0;
	for (size_t c = 0; c < validation.cells.size(); c++) {
		Every4096(interrupted, c);
		const Label &cell = validation.cells[c].label;
		const int cd = cell.Depth();
		const Label cstart = cell.Shl(h.paving.depth - cd);
		for (; next < nodes.size() && !(cstart < nodes[next].start); next++) {
			PopTo(nodes, open, [&](const Node &p) { return Contains(p, nodes[next]); });
			open.push_back(next);
		}
		PopTo(nodes, open, [&](const Node &p) { return Contains(p, cell, cd); });
		if (!open.empty()) {
			w[open.back()] += double(validation.cells[c].count);
		}
	}
	return w;
}

Atoms MakeAtoms(const Histogram &h, const std::vector<std::vector<Leaf>> &cands, const Validation &validation,
                const Interrupted &interrupted) {
	const size_t k = cands.size();
	const auto nodes = Family(h, cands, interrupted);
	std::vector<double> dens, rem;
	SweepDensities(h, nodes, k, dens, rem, interrupted);
	const auto w = ValidationCounts(h, nodes, validation, interrupted);
	Atoms out;
	out.k = k;
	for (size_t a = 0; a < nodes.size(); a++) {
		Every4096(interrupted, a);
		// a node its family children cover leaves only rounding: compared with its own volume, not the largest
		// leaf's, so a real leaf 47 or more levels below the shallowest stays an atom
		if (rem[a] > 1e-14 * h.paving.VolumeAt(nodes[a].depth)) {
			out.vol.push_back(rem[a]);
			out.dens.insert(out.dens.end(), dens.begin() + int64_t(a * k), dens.begin() + int64_t((a + 1) * k));
			out.w.push_back(w[a] / double(validation.n));
		}
	}
	return out;
}

std::vector<double> Deltas(const Atoms &atoms, const Interrupted &interrupted) {
	const size_t k = atoms.k, m = atoms.vol.size();
	std::vector<double> deltas(k, 0.0), integral(k);
	for (size_t i = 0; i < k; i++) {
		for (size_t j = 0; j < k; j++) {
			if (i == j) {
				continue;
			}
			Every4096(interrupted, 0); // once per pair: each pair is a pass over every atom
			std::fill(integral.begin(), integral.end(), 0.0);
			double mass = 0;
			for (size_t a = 0; a < m; a++) {
				const double *d = &atoms.dens[a * k];
				if (d[i] > d[j]) {
					for (size_t t = 0; t < k; t++) {
						integral[t] += atoms.vol[a] * d[t];
					}
					mass += atoms.w[a];
				}
			}
			for (size_t t = 0; t < k; t++) {
				deltas[t] = std::max(deltas[t], std::fabs(integral[t] - mass));
			}
		}
	}
	return deltas;
}

//! The number of leaves after `step` merges.
int64_t LeavesOf(const std::vector<PathStep> &path, size_t step) {
	return path[std::min(step, path.size() - 1)].n_leaves;
}

struct Round {
	size_t best, finer; //!< the best state, and the next finer candidate
};

//! One mdeStep: from the state `largest` (in merges), k states `stepSize` merges apart towards `stop` leaves.
Round MdeRound(const Histogram &h, const std::vector<PathStep> &path, size_t largest, int64_t stop, int64_t k,
               const Validation &validation, const Interrupted &interrupted) {
	const size_t last = path.size() - 1;
	const int64_t stop_index = LeavesOf(path, largest) - stop;
	const int64_t step = std::max<int64_t>(stop_index / (k - 1), 1);
	const int64_t lim = std::min(stop_index, LeavesOf(path, largest) - 1);
	std::set<size_t> unique;
	for (int64_t i = 0; i <= std::max<int64_t>(lim, 0) / step; i++) {
		unique.insert(std::min(largest + size_t(i * step), last));
	}
	const std::vector<size_t> steps(unique.rbegin(), unique.rend()); // coarsest first
	const auto deltas = MdeDeltas(h, path, steps, validation, interrupted);
	const size_t b = size_t(std::min_element(deltas.begin(), deltas.end()) - deltas.begin()); // coarsest on ties
	return Round {steps[b], steps[std::min(b + 1, steps.size() - 1)]};
}

} // namespace

std::vector<double> MdeDeltas(const Histogram &h, const std::vector<PathStep> &path, const std::vector<size_t> &steps,
                              const Validation &validation, const Interrupted &interrupted) {
	return Deltas(MakeAtoms(h, LeavesAt(h, path, steps, interrupted), validation, interrupted), interrupted);
}

std::vector<double> MdeAtomIntegrals(const Histogram &h, const std::vector<PathStep> &path,
                                     const std::vector<size_t> &steps, const Validation &validation) {
	const auto atoms = MakeAtoms(h, LeavesAt(h, path, steps), validation, nullptr);
	std::vector<double> out(atoms.k, 0.0);
	for (size_t a = 0; a < atoms.vol.size(); a++) {
		for (size_t t = 0; t < atoms.k; t++) {
			out[t] += atoms.vol[a] * atoms.dens[a * atoms.k + t];
		}
	}
	return out;
}

MdeChoice SelectMde(const Histogram &h, const std::vector<PathStep> &path, const Validation &validation, int k,
                    const Interrupted &interrupted) {
	if (k < 4) {
		throw Error("rp: mde needs k >= 4 (getMDE does not end for k <= 3), not " + std::to_string(k));
	}
	if (path.empty() || path[0].n_leaves < k) {
		throw Error("rp: mde needs at least k = " + std::to_string(k) + " leaves in the histogram");
	}
	if (validation.n == 0) {
		throw Error("rp: mde needs validation points");
	}
	Round r = MdeRound(h, path, 0, 1, k, validation, interrupted);
	MdeChoice out;
	out.at_finest = r.best == 0;
	int64_t diff = LeavesOf(path, r.finer) - LeavesOf(path, r.best);
	while (2 * diff > k) {
		r = MdeRound(h, path, r.finer, LeavesOf(path, r.finer) - 2 * diff, k, validation, interrupted);
		diff = LeavesOf(path, r.finer) - LeavesOf(path, r.best);
	}
	if (diff > 1) {
		r = MdeRound(h, path, r.finer, LeavesOf(path, r.finer) - 2 * diff, 2 * diff + 1, validation, interrupted);
	}
	out.step = r.best;
	return out;
}

} // namespace rp
