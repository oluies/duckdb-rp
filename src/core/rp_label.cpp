// Labels and the paving geometry (rp_core.hpp).
#include "rp_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rp {

Label Label::Ancestor(int k) const {
	if (k <= 0) {
		return *this;
	}
	if (k >= 64) {
		return Label {0, hi >> (k - 64)};
	}
	return Label {hi >> k, (lo >> k) | (hi << (64 - k))};
}

static int MsbIndex(uint64_t v) {
	int i = -1;
	while (v) {
		v >>= 1;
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
// and 2 hi finite no midpoint overflows (an overflowed mid would silently send every point one way).
static void CheckBox(const double *lo, const double *hi, int d) {
	for (int i = 0; i < d; i++) {
		if (!std::isfinite(lo[i]) || !std::isfinite(hi[i]) || !(lo[i] < hi[i]) || !std::isfinite(hi[i] - lo[i]) ||
		    !std::isfinite(2 * lo[i]) || !std::isfinite(2 * hi[i])) {
			throw Error("rp: root box needs finite lo[i] < hi[i], with |lo[i]|, |hi[i]| <= DBL_MAX / 2 (coordinate " +
			            std::to_string(i + 1) + ")");
		}
	}
}

Paving Paving::Make(const double *lo, const double *hi, int d, int depth) {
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
	p.root_volume = 1;
	for (int i = 0; i < d; i++) {
		p.root_volume *= hi[i] - lo[i];
	}
	return p;
}

double Paving::VolumeAt(int k) const {
	return std::ldexp(root_volume, -k);
}

bool Paving::SameGeometry(const Paving &o) const {
	return d == o.d && depth == o.depth && lo == o.lo && hi == o.hi;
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
	uint32_t limb[4] = {uint32_t(l.hi >> 32), uint32_t(l.hi), uint32_t(l.lo >> 32), uint32_t(l.lo)};
	std::string digits;
	bool nonzero = true;
	while (nonzero) {
		uint64_t rem = 0;
		nonzero = false;
		for (auto &w : limb) {
			uint64_t cur = (rem << 32) | w;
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
