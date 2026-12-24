// The root box from a sample's hull (rp_core.hpp; NOTES.md, Section 18). Every step is exact in doubles: no
// floating log2, no midpoint or difference trusted without its rounding error.
#include "rp_core.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace rp {

namespace {

//! The bit length of the integer k (a double holding an integer), as BigInt.bitLength: for k < 0 that of -k - 1.
int BitLength(double k) {
	if (k == 0 || k == -1) {
		return 0;
	}
	const double a = std::fabs(k);
	const int e = std::ilogb(a);
	const bool power_of_two = std::ldexp(1.0, e) == a;
	return k < 0 && power_of_two ? e : e + 1;
}

//! floor(log2(hi - lo)) of the exact difference, for finite lo < hi: from fl(hi - lo) and its rounding error
//! (Knuth's TwoSum), since fl(hi - lo) can round up to a power of two the exact difference is below.
int FloorLog2Difference(double lo, double hi, int axis) {
	const double s = hi - lo;
	if (!std::isfinite(s)) {
		throw Error("rp_root_box: axis " + std::to_string(axis) + " of the hull is wider than a double");
	}
	const double hi_part = s + lo;
	const double err = (hi - hi_part) + (-lo - (s - hi_part));
	const int e = std::ilogb(s);
	return std::ldexp(1.0, e) == s && err < 0 ? e - 1 : e;
}

//! floor(x / 2^k), exactly.
double FloorScaled(double x, int k) {
	if (std::fabs(x) < std::ldexp(1.0, k)) {
		return x < 0 ? -1.0 : 0.0;
	}
	return std::floor(std::ldexp(x, -k));
}

//! The exponent of ulp(x): the resolution of a constant axis.
int UlpExponent(double x) {
	return x == 0 ? -1074 : std::max(std::ilogb(x) - 52, -1074);
}

void CheckRepresentable(double lo, double hi, int axis) {
	if (!std::isfinite(lo) || !std::isfinite(hi)) {
		throw Error("rp_root_box: the root box's axis " + std::to_string(axis) + " does not fit in doubles");
	}
}

//! Dfn-RootBoxR on one axis; returns the side exponent.
int AxisR(double m, double big_m, int axis, double *lo, double *hi) {
	const int k = m == big_m ? UlpExponent(m) : FloorLog2Difference(m, big_m, axis) + 1;
	if (k > 1023) {
		throw Error("rp_root_box: axis " + std::to_string(axis) + " of the hull is wider than a double");
	}
	const double q = FloorScaled(m, k);
	const double sides = FloorScaled(big_m, k) > q ? 2.0 : 1.0;
	*lo = std::ldexp(q, k);
	*hi = std::ldexp(q + sides, k);
	CheckRepresentable(*lo, *hi, axis);
	return sides == 2.0 ? k + 1 : k;
}

//! The centred cube's sub-box at the common ancestor of the unit cells `first` and `last` (integer indices per
//! axis): bisect the first widest side (with equal sides, the axes in turn) while both lie on one side of it.
void CentredDescent(const std::vector<double> &first, const std::vector<double> &last, int k, RootBox *box,
                    std::vector<int> *exps) {
	const int d = int(first.size());
	box->lo.assign(d, -std::ldexp(1.0, k));
	exps->assign(d, k + 1);
	for (int t = 0; t < d * (k + 1); t++) {
		const int j = t % d;
		const double half = std::ldexp(1.0, (*exps)[j] - 1);
		const double mid = box->lo[j] + half;
		const bool left = last[j] < mid, right = first[j] >= mid;
		if (!left && !right) {
			break;
		}
		if (mid - box->lo[j] != half) {
			throw Error("rp_root_box: the centred root box's axis " + std::to_string(j) + " does not fit in doubles");
		}
		box->lo[j] = right ? mid : box->lo[j];
		(*exps)[j]--;
	}
}

void Centred(const double *mins, const double *maxs, int d, RootBox *box, std::vector<int> *exps) {
	std::vector<double> first(d), last(d);
	int k = 0;
	for (int j = 0; j < d; j++) {
		first[j] = std::floor(mins[j]);
		last[j] = std::floor(maxs[j]);
		k = std::max({k, BitLength(first[j]), BitLength(last[j])});
	}
	if (k > 1022) {
		throw Error("rp_root_box: the centred cube around this hull does not fit in doubles");
	}
	CentredDescent(first, last, k, box, exps);
	box->hi.resize(d);
	for (int j = 0; j < d; j++) {
		box->hi[j] = box->lo[j] + std::ldexp(1.0, (*exps)[j]);
		if (box->hi[j] - box->lo[j] != std::ldexp(1.0, (*exps)[j])) {
			throw Error("rp_root_box: the centred root box's axis " + std::to_string(j) + " does not fit in doubles");
		}
	}
}

void CheckHull(const double *mins, const double *maxs, int d) {
	if (d < 1) {
		throw Error("rp_root_box: the hull needs at least one axis");
	}
	for (int j = 0; j < d; j++) {
		if (!std::isfinite(mins[j]) || !std::isfinite(maxs[j])) {
			throw Error("rp_root_box: axis " + std::to_string(j) + " of the hull is not finite");
		}
		if (mins[j] > maxs[j]) {
			throw Error("rp_root_box: axis " + std::to_string(j) + " of the hull has min > max");
		}
	}
}

} // namespace

RootBox RootBoxOfHull(const double *mins, const double *maxs, int d, RootKind kind) {
	CheckHull(mins, maxs, d);
	RootBox box;
	std::vector<int> exps(d);
	if (kind == RootKind::Centred) {
		Centred(mins, maxs, d, &box, &exps);
	} else {
		box.lo.resize(d);
		box.hi.resize(d);
		for (int j = 0; j < d; j++) {
			exps[j] = AxisR(mins[j], maxs[j], j, &box.lo[j], &box.hi[j]);
		}
	}
	for (int e : exps) {
		box.unit_depth += std::max(e, 0);
	}
	return box;
}

} // namespace rp
