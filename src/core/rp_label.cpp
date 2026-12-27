// Labels and the paving geometry (rp_core.hpp).
#include "rp_core.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace rp {

Label Label::Ancestor(int k) const {
	if (k <= 0) {
		return *this;
	}
	if (k >= 64) {
		return Label {0, hi >> unsigned(k - 64)};
	}
	return Label {hi >> unsigned(k), (lo >> unsigned(k)) | (hi << unsigned(64 - k))};
}

Label Label::Shl(int k) const {
	if (k <= 0) {
		return *this;
	}
	if (k >= 64) {
		return Label {lo << unsigned(k - 64), 0};
	}
	return Label {(hi << unsigned(k)) | (lo >> unsigned(64 - k)), lo << unsigned(k)};
}

static int MsbIndex(uint64_t v) {
	int i = -1;
	while (v) {
		v >>= 1u;
		i++;
	}
	return i;
}

int Label::Depth() const {
	return hi ? 64 + MsbIndex(hi) : MsbIndex(lo);
}

std::vector<int> SplitOrder(const double *lo, const double *hi, int d, int depth) {
	std::vector<double> widths(d);
	for (int i = 0; i < d; i++) {
		widths[i] = hi[i] - lo[i];
	}
	std::vector<int> order(depth);
	for (int k = 0; k < depth; k++) {
		int axis = 0;
		for (int j = 1; j < d; j++) {
			if (widths[axis] < widths[j]) { // strict: ties keep the lowest index
				axis = j;
			}
		}
		order[k] = axis;
		widths[axis] /= 2;
	}
	return order;
}

// Every midpoint is (lo' + hi') / 2 of a sub-box of the root, and |lo' + hi'| <= 2 max(|lo|, |hi|): with 2 lo
// and 2 hi finite no midpoint overflows (an overflowed mid would silently send every point one way). Finite 2 lo
// and 2 hi also make lo, hi (not NaN, not infinite) and hi - lo (at most DBL_MAX) finite.
static bool ValidSide(double lo, double hi) {
	return std::isfinite(2 * lo) && std::isfinite(2 * hi) && lo < hi;
}

static void CheckBox(const double *lo, const double *hi, int d) {
	for (int i = 0; i < d; i++) {
		if (!ValidSide(lo[i], hi[i])) {
			throw Error("rp: root box needs finite lo[i] < hi[i], with |lo[i]|, |hi[i]| <= DBL_MAX / 2 (coordinate " +
			            std::to_string(i + 1) + ")");
		}
	}
}

// The product of the widths, accumulated as mantissa and exponent so that an intermediate product cannot
// overflow or underflow when the result fits (widths 1e200, 1e200, 1e-200 give 1e200). Every cell volume
// root * 2^-k, k <= depth, must be a finite normal double, or densities would be infinite or zero.
static double RootVolume(const double *lo, const double *hi, int d, int depth) {
	double mant = 1; // in [0.5, 1) after the first step
	int64_t exponent = 0;
	for (int i = 0; i < d; i++) {
		int e_width = 0, e_prod = 0;
		const double m_width = std::frexp(hi[i] - lo[i], &e_width);
		mant = std::frexp(mant * m_width, &e_prod);
		exponent += e_width + e_prod;
	}
	// smallest volume root * 2^-depth must be normal; the largest (the root) finite
	if (exponent > DBL_MAX_EXP || exponent - depth < DBL_MIN_EXP) {
		throw Error("rp: the root box volume, or its depth-D cell volume, is outside the range of DOUBLE");
	}
	return std::ldexp(mant, static_cast<int>(exponent));
}

Paving Paving::Make(const double *lo, const double *hi, int d, int depth, bool need_volume) {
	if (d < 1) {
		throw Error("rp: dimension must be at least 1");
	}
	if (depth < 0 || depth > kMaxDepth) {
		throw Error("rp: depth D must be between 0 and 127 (labels are UHUGEINT); got " + std::to_string(depth));
	}
	CheckBox(lo, hi, d);
	Paving p;
	p.d = d;
	p.depth = depth;
	p.lo.assign(lo, lo + d);
	p.hi.assign(hi, hi + d);
	p.order = SplitOrder(lo, hi, d, depth);
	p.root_volume = need_volume ? RootVolume(lo, hi, d, depth) : 0.0;
	return p;
}

double Paving::VolumeAt(int k) const {
	return std::ldexp(root_volume, -k);
}

bool Paving::SameGeometry(const Paving &o) const {
	return depth == o.depth && SameBox(o);
}

bool Paving::SameBox(const Paving &o) const {
	return d == o.d && lo == o.lo && hi == o.hi;
}

static bool InsideRoot(const Paving &p, const double *x) {
	for (int i = 0; i < p.d; i++) {
		if (!(x[i] >= p.lo[i] && x[i] <= p.hi[i])) { // also rejects NaN
			return false;
		}
	}
	return true;
}

bool CellOf(const Paving &p, const double *x, double *work, Label *out) {
	if (!InsideRoot(p, x)) {
		return false;
	}
	double *lo = work;
	double *hi = work + p.d;
	std::memcpy(lo, p.lo.data(), sizeof(double) * p.d);
	std::memcpy(hi, p.hi.data(), sizeof(double) * p.d);
	Label lab = Label::Root();
	for (int k = 0; k < p.depth; k++) {
		const int a = p.order[k];
		const double mid = (lo[a] + hi[a]) / 2.0;
		const unsigned right = x[a] >= mid;
		(right ? lo[a] : hi[a]) = mid;
		lab = lab.Child(right);
	}
	*out = lab;
	return true;
}

std::string ToString(const Label &l) {
	// repeated division of the 128-bit value by 10, via four 32-bit limbs
	uint32_t limb[4] = {uint32_t(l.hi >> 32u), uint32_t(l.hi), uint32_t(l.lo >> 32u), uint32_t(l.lo)};
	std::string digits;
	bool nonzero = true;
	while (nonzero) {
		uint64_t rem = 0;
		nonzero = false;
		for (auto &w : limb) {
			uint64_t cur = (rem << 32u) | w;
			w = uint32_t(cur / 10);
			rem = cur % 10;
			nonzero |= w != 0;
		}
		digits.push_back(char('0' + rem));
	}
	std::reverse(digits.begin(), digits.end());
	return digits;
}

} // namespace rp
