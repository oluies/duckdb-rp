// Axis-rule pavings (NOTES.md, Section 21): SparkDensityTree v0.2.0's AxisRule.fitFrom, choose, admissible and rho0,
// checked against vectors its own fitLocal wrote (test/core/data/axis_rule_vectors.txt).
#include "rp_axisrule.hpp"

#include <algorithm>
#include <cmath>

namespace rp {

namespace {

//! The sides of a node's box: the root widths halved once per cut on each axis (exact: powers of two).
std::vector<double> Sides(const Paving &p, const std::vector<int> &cuts) {
	std::vector<double> s(size_t(p.d));
	for (int j = 0; j < p.d; j++) {
		s[size_t(j)] = std::ldexp(p.hi[size_t(j)] - p.lo[size_t(j)], -cuts[size_t(j)]);
	}
	return s;
}

//! rho_0 of a node from its cuts per axis, without building its sides (the same comparisons as Sides then Rho0).
int Rho0(const Paving &p, const std::vector<int> &cuts) {
	int best = 0;
	double widest = std::ldexp(p.hi[0] - p.lo[0], -cuts[0]);
	for (int j = 1; j < p.d; j++) {
		const double s = std::ldexp(p.hi[size_t(j)] - p.lo[size_t(j)], -cuts[size_t(j)]);
		if (s > widest) {
			best = j;
			widest = s;
		}
	}
	return best;
}

//! rho_0: the first widest side, ties to the lowest index.
int Rho0(const std::vector<double> &s) {
	int best = 0;
	for (int j = 1; j < int(s.size()); j++) {
		if (s[size_t(j)] > s[size_t(best)]) {
			best = j;
		}
	}
	return best;
}

//! Axis j may be cut under the guard g: afterwards no side is more than 2^g times another (side_j / 2 >= max /
//! 2^g, exact in powers of two).
bool Admissible(const std::vector<double> &s, int j, int g) {
	const double widest = *std::max_element(s.begin(), s.end());
	return std::ldexp(s[size_t(j)], g - 1) >= widest;
}

//! a * b > c * d for 64-bit a, b, c, d, exactly (the noise gate's gap^2 > z2 c).
bool ProductGreater(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
	auto mul = [](uint64_t x, uint64_t y, uint64_t &hi, uint64_t &lo) {
		const uint64_t x0 = x & 0xFFFFFFFFU, x1 = x >> 32U, y0 = y & 0xFFFFFFFFU, y1 = y >> 32U;
		const uint64_t p00 = x0 * y0, p01 = x0 * y1, p10 = x1 * y0, p11 = x1 * y1;
		const uint64_t mid = (p00 >> 32U) + (p01 & 0xFFFFFFFFU) + (p10 & 0xFFFFFFFFU);
		lo = (mid << 32U) | (p00 & 0xFFFFFFFFU);
		hi = p11 + (p01 >> 32U) + (p10 >> 32U) + (mid >> 32U);
	};
	uint64_t h1 = 0, l1 = 0, h2 = 0, l2 = 0;
	mul(a, b, h1, l1);
	mul(c, d, h2, l2);
	return h1 != h2 ? h1 > h2 : l1 > l2;
}

//! choose: the admissible axis of largest |a - b| (a, b the halves' counts), ties to the longest side then the lowest
//! index, taken over rho_0's only past the noise gate.
//! Axis j beats `best`: a larger |a - b|, or an equal one on a longer side, or an equal side of lower index.
bool Beats(uint64_t dj, uint64_t db, const std::vector<double> &s, int j, int best) {
	if (dj != db) {
		return dj > db;
	}
	return s[size_t(j)] > s[size_t(best)] || (s[size_t(j)] == s[size_t(best)] && j < best);
}

int Choose(uint64_t c, const std::vector<uint64_t> &rights, const std::vector<double> &s, int g, uint64_t z2) {
	const int j0 = Rho0(s);
	auto diff = [&](int j) {
		const uint64_t r = rights[size_t(j)], l = c - r;
		return l > r ? l - r : r - l;
	};
	int best = j0;
	for (int j = 0; j < int(s.size()); j++) {
		if (Admissible(s, j, g) && Beats(diff(j), diff(best), s, j, best)) {
			best = j;
		}
	}
	const uint64_t gap = diff(best) - diff(j0); // best starts at j0 and only moves to a larger or equal |a - b|
	return ProductGreater(gap, gap, z2, c) ? best : j0;
}

//! Bit `bit` (0 the lowest) of axis j's index in a packed key.
bool KeyBit(const Label &key, int offset, int bit) {
	const int at = offset + bit;
	return at < 64 ? ((key.lo >> unsigned(at)) & 1U) != 0 : ((key.hi >> unsigned(at - 64)) & 1U) != 0;
}

//! The top-down fit, one node at a time (each node's decision is its own, so the order of nodes does not matter).
class Fitter {
public:
	Fitter(const Paving &p, const std::vector<int> &bits, double threshold, const AxisRuleParams &params,
	       const Interrupted &interrupted)
	    : p_(p), bits_(bits), threshold_(threshold), params_(params), interrupted_(interrupted) {
		int off = 0;
		for (int b : bits_) {
			offsets_.push_back(off);
			off += b;
		}
	}
	void Fit(std::vector<Cell> &keys, AxisFit &out) {
		std::vector<int> cuts(size_t(p_.d), 0);
		Node(Label::Root(), 0, cuts, keys.begin(), keys.end(), out);
	}

private:
	using It = std::vector<Cell>::iterator;

	//! The bit axis j's next cut reads: its index's bit below the cuts made so far.
	int BitAt(int j, const std::vector<int> &cuts) const {
		const int bit = bits_[size_t(j)] - 1 - cuts[size_t(j)];
		if (bit < 0) {
			throw Error("rp: axis rule: a cut needs a finer key than " + std::to_string(bits_[size_t(j)]) + " bits");
		}
		return bit;
	}
	void CheckInterrupt() {
		if ((++visited_ & 4095U) == 0 && interrupted_ && interrupted_()) {
			throw InterruptedError();
		}
	}
	//! The points in the right half of a cut along each axis (0 for an axis whose key has no bit left).
	std::vector<uint64_t> Rights(const std::vector<int> &cuts, It first, It last) const {
		std::vector<uint64_t> rights(size_t(p_.d), 0);
		for (int j = 0; j < p_.d; j++) {
			const int bit = bits_[size_t(j)] - 1 - cuts[size_t(j)];
			for (It it = first; bit >= 0 && it != last; ++it) {
				rights[size_t(j)] += KeyBit(it->label, offsets_[size_t(j)], bit) ? it->count : 0;
			}
		}
		return rights;
	}
	void Node(const Label &v, int t, std::vector<int> &cuts, It first, It last, AxisFit &out) {
		CheckInterrupt();
		uint64_t c = 0;
		for (It it = first; it != last; ++it) {
			c += it->count;
		}
		// an empty node is never split, whatever the threshold (a negative one would expand every empty subtree)
		if (c == 0 || !(double(c) > threshold_) || t >= p_.depth) {
			if (c > 0) {
				out.leaves.push_back(Leaf {v, c});
			}
			return;
		}
		const auto rights = Rights(cuts, first, last);
		const auto sides = Sides(p_, cuts);
		const int axis = Choose(c, rights, sides, params_.guard, params_.noise);
		out.entries.emplace_back(v, axis);
		if (axis != Rho0(sides)) {
			out.rule.emplace_back(v, axis);
		}
		const int bit = BitAt(axis, cuts);
		const int off = offsets_[size_t(axis)];
		It mid = std::partition(first, last, [&](const Cell &k) { return !KeyBit(k.label, off, bit); });
		cuts[size_t(axis)]++;
		Node(v.Child(0), t + 1, cuts, first, mid, out);
		Node(v.Child(1), t + 1, cuts, mid, last, out);
		cuts[size_t(axis)]--;
	}

	const Paving &p_;
	const std::vector<int> &bits_;
	std::vector<int> offsets_;
	double threshold_;
	AxisRuleParams params_;
	const Interrupted &interrupted_;
	uint64_t visited_ = 0;
};

} // namespace

std::vector<int> AxisKeyBits(const Paving &p, int guard) {
	if (guard < 1) {
		throw Error("rp: guard must be at least 1, not " + std::to_string(guard));
	}
	std::vector<int> bits(size_t(p.d));
	int total = 0;
	for (int j = 0; j < p.d; j++) {
		double sum = 0; // sum_i log2(w_j / w_i)
		for (int i = 0; i < p.d; i++) {
			sum += std::log2((p.hi[size_t(j)] - p.lo[size_t(j)]) / (p.hi[size_t(i)] - p.lo[size_t(i)]));
		}
		const double a = std::floor((double(p.depth) + sum) / double(p.d)) + guard + 1;
		bits[size_t(j)] = int(std::max(0.0, std::min(double(p.depth), a)));
		total += bits[size_t(j)];
	}
	if (total > 127) { // and a marker bit above them
		throw Error("rp: axes := 'data' needs keys of " + std::to_string(total) +
		            " bits, over 127: use a smaller D or guard (about D + d * (guard + 1) <= 127)");
	}
	return bits;
}

bool AxisKey(const Paving &p, const std::vector<int> &bits, const double *x, Label *key) {
	Label k {0, 0};
	int off = 0;
	for (int j = 0; j < p.d; j++) {
		const double v = x[j];
		if (!(v >= p.lo[size_t(j)] && v <= p.hi[size_t(j)])) { // also NaN
			return false;
		}
		double lo = p.lo[size_t(j)], hi = p.hi[size_t(j)];
		for (int b = bits[size_t(j)] - 1; b >= 0; b--) {
			const double mid = (lo + hi) / 2.0;
			const bool right = v >= mid;
			(right ? lo : hi) = mid;
			if (right) {
				const int at = off + b;
				(at < 64 ? k.lo : k.hi) |= uint64_t(1) << unsigned(at % 64);
			}
		}
		off += bits[size_t(j)];
	}
	(off < 64 ? k.lo : k.hi) |= uint64_t(1) << unsigned(off % 64); // the marker: a label of depth `off`, never 0
	*key = k;
	return true;
}

AxisFit FitAxisRule(const Paving &p, const std::vector<int> &bits, std::vector<Cell> keys, double threshold,
                    const AxisRuleParams &params, const Interrupted &interrupted) {
	AxisFit out;
	Fitter(p, bits, threshold, params, interrupted).Fit(keys, out);
	std::sort(out.rule.begin(), out.rule.end());
	return out;
}

bool CellOfRule(const Paving &p, const std::unordered_map<Label, int, LabelHash> &rule, const double *x, double *work,
                Label *out) {
	for (int j = 0; j < p.d; j++) {
		if (!(x[j] >= p.lo[size_t(j)] && x[j] <= p.hi[size_t(j)])) {
			return false;
		}
	}
	double *lo = work, *hi = work + p.d;
	thread_local std::vector<int> cuts; // no allocation per point (rp_density calls this for every row)
	cuts.assign(size_t(p.d), 0);
	for (int j = 0; j < p.d; j++) {
		lo[j] = p.lo[size_t(j)];
		hi[j] = p.hi[size_t(j)];
	}
	Label lab = Label::Root();
	for (int k = 0; k < p.depth; k++) {
		auto it = rule.find(lab);
		const int a = it != rule.end() ? it->second : Rho0(p, cuts);
		const double mid = (lo[a] + hi[a]) / 2.0;
		const unsigned right = x[a] >= mid;
		(right ? lo[a] : hi[a]) = mid;
		lab = lab.Child(right);
		cuts[size_t(a)]++;
	}
	*out = lab;
	return true;
}

} // namespace rp
