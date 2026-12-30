// The minimum distance estimate on the coarsening path (NOTES.md, Section 20): SparkDensityTree's getMDE and
// mdeStep, as notebooks/sparkdensitytree_examples.py ported them (mde_step, get_mde, atoms, scheffe_deltas).
#include "rp_mde.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <unordered_map>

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

//! The candidates' leaves as one family of nested nodes: each node once, with the candidates that have it as a
//! leaf and their densities there.
struct Family {
	std::unordered_map<Label, size_t, LabelHash> index;
	std::vector<Label> labels;
	std::vector<std::vector<std::pair<size_t, double>>> owners;

	Family(const Histogram &h, const std::vector<std::vector<Leaf>> &cands, const Interrupted &interrupted) {
		size_t seen = 0;
		for (size_t t = 0; t < cands.size(); t++) {
			for (const auto &leaf : cands[t]) {
				Every4096(interrupted, seen++);
				Add(leaf.label).emplace_back(t, h.Density(leaf));
			}
		}
	}
	std::vector<std::pair<size_t, double>> &Add(const Label &l) {
		auto it = index.emplace(l, labels.size()).first;
		if (it->second == labels.size()) {
			labels.push_back(l);
			owners.emplace_back();
		}
		return owners[it->second];
	}
	//! The deepest node of the family at or above `l` (up = 0 is `l` itself), from `from` levels up.
	bool Above(const Label &l, int from, size_t *node) const {
		for (int up = from; up <= l.Depth(); up++) {
			auto it = index.find(l.Ancestor(up));
			if (it != index.end()) {
				*node = it->second;
				return true;
			}
		}
		return false;
	}
};

//! Candidate t's density on node a: that of t's leaf holding it, the node itself or an ancestor; 0 where t has none.
std::vector<double> AtomDensities(const Family &f, size_t k, const Interrupted &interrupted) {
	std::vector<double> dens(f.labels.size() * k, 0.0);
	for (size_t a = 0; a < f.labels.size(); a++) {
		Every4096(interrupted, a);
		for (int up = 0; up <= f.labels[a].Depth(); up++) {
			auto it = f.index.find(f.labels[a].Ancestor(up));
			if (it == f.index.end()) {
				continue;
			}
			for (const auto &o : f.owners[it->second]) {
				dens[a * k + o.first] = o.second;
			}
		}
	}
	return dens;
}

//! Each node's volume less its family children's: the atom it stands for.
std::vector<double> RemainingVolumes(const Histogram &h, const Family &f, const Interrupted &interrupted) {
	std::vector<double> rem(f.labels.size());
	for (size_t a = 0; a < f.labels.size(); a++) {
		Every4096(interrupted, a);
		rem[a] += h.paving.VolumeAt(f.labels[a].Depth());
		size_t parent;
		if (f.Above(f.labels[a], 1, &parent)) {
			rem[parent] -= h.paving.VolumeAt(f.labels[a].Depth());
		}
	}
	return rem;
}

//! Validation points per atom: a cell's atom is its deepest ancestor (or itself) in the family; cells outside every
//! leaf count only in the denominator.
std::vector<double> ValidationCounts(const Family &f, const Validation &validation, const Interrupted &interrupted) {
	std::vector<double> w(f.labels.size(), 0.0);
	for (size_t c = 0; c < validation.cells.size(); c++) {
		Every4096(interrupted, c);
		const auto &cell = validation.cells[c];
		size_t atom;
		if (f.Above(cell.label, 0, &atom)) {
			w[atom] += double(cell.count);
		}
	}
	return w;
}

Atoms MakeAtoms(const Histogram &h, const std::vector<std::vector<Leaf>> &cands, const Validation &validation,
                const Interrupted &interrupted) {
	const size_t k = cands.size();
	const Family f(h, cands, interrupted);
	const auto dens = AtomDensities(f, k, interrupted);
	const auto rem = RemainingVolumes(h, f, interrupted);
	const auto w = ValidationCounts(f, validation, interrupted);
	Atoms out;
	out.k = k;
	for (size_t a = 0; a < f.labels.size(); a++) {
		Every4096(interrupted, a);
		// a node its family children cover leaves only rounding: compared with its own volume, not the largest
		// leaf's, so a real leaf 47 or more levels below the shallowest stays an atom
		if (rem[a] > 1e-14 * h.paving.VolumeAt(f.labels[a].Depth())) {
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
