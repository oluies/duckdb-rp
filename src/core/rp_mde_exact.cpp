// The exact gap search on the backtrack path P (NOTES.md, Section 20, algorithm 2): SparkDensityTree v0.2.0's
// l1mde/refined Selection.search with Backtrack.LeastCount, P (not chains), no floor. A port of the Scala, checked
// case by case against vectors it wrote (test/core/data/mde_exact_vectors.txt): the same states scored and chosen.
#include "rp_mde.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace rp {

namespace {

// Portable integer arithmetic: no unsigned __int128 or compiler builtins (MSVC has neither). Carries and borrows wrap
// on purpose.

//! a + b + carry, the carry out (0 or 1) left in carry.
RP_WRAPS_ON_PURPOSE uint64_t AddCarry(uint64_t a, uint64_t b, uint64_t &carry) {
	const uint64_t s = a + b;
	const uint64_t c1 = s < a ? 1 : 0;
	const uint64_t t = s + carry;
	const uint64_t c2 = t < s ? 1 : 0;
	carry = c1 + c2;
	return t;
}

//! a - b - borrow, the borrow out (0 or 1) left in borrow.
RP_WRAPS_ON_PURPOSE uint64_t SubBorrow(uint64_t a, uint64_t b, uint64_t &borrow) {
	const uint64_t d = a - b;
	const uint64_t b1 = a < b ? 1 : 0;
	const uint64_t t = d - borrow;
	const uint64_t b2 = d < borrow ? 1 : 0;
	borrow = b1 + b2;
	return t;
}

//! The 128-bit product a b as (hi, lo), from 32-bit halves.
RP_WRAPS_ON_PURPOSE void Mul64(uint64_t a, uint64_t b, uint64_t &hi, uint64_t &lo) {
	const uint64_t a0 = a & 0xFFFFFFFFU, a1 = a >> 32U, b0 = b & 0xFFFFFFFFU, b1 = b >> 32U;
	const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
	const uint64_t mid = (p00 >> 32U) + (p01 & 0xFFFFFFFFU) + (p10 & 0xFFFFFFFFU);
	lo = (mid << 32U) | (p00 & 0xFFFFFFFFU);
	hi = p11 + (p01 >> 32U) + (p10 >> 32U) + (mid >> 32U);
}

//! The number of significant bits of x (0 for 0).
int BitLength(uint64_t x) {
	int n = 0;
	for (; x; x >>= 1U) {
		n++;
	}
	return n;
}

//! A 128-bit unsigned integer as two limbs: arc lengths (a sum of |a - b| over the path) and volumes in cells.
struct U128 {
	uint64_t hi = 0, lo = 0;

	static U128 Pow2(unsigned k) { // k < 128
		U128 out;
		(k < 64 ? out.lo : out.hi) = uint64_t(1) << (k % 64U);
		return out;
	}
	U128 operator+(const U128 &o) const {
		uint64_t c = 0;
		U128 out;
		out.lo = AddCarry(lo, o.lo, c);
		out.hi = AddCarry(hi, o.hi, c);
		return out;
	}
	//! *this - o, for *this >= o.
	U128 operator-(const U128 &o) const {
		uint64_t b = 0;
		U128 out;
		out.lo = SubBorrow(lo, o.lo, b);
		out.hi = SubBorrow(hi, o.hi, b);
		return out;
	}
	//! *this times a small factor, for a product below 2^128.
	U128 Times(uint64_t k) const {
		U128 out;
		uint64_t carry_hi = 0;
		Mul64(lo, k, carry_hi, out.lo);
		uint64_t h_hi = 0, h_lo = 0;
		Mul64(hi, k, h_hi, h_lo);
		out.hi = h_lo + carry_hi;
		return out;
	}
	bool operator<(const U128 &o) const {
		return hi != o.hi ? hi < o.hi : lo < o.lo;
	}
	bool operator>=(const U128 &o) const {
		return !(*this < o);
	}
	//! The nearest double, rounded once (as Java's BigInteger.doubleValue): shifted into 64 bits with a sticky bit.
	double ToDouble() const {
		if (hi == 0) {
			return double(lo);
		}
		const int k = BitLength(hi);
		const uint64_t dropped = k == 64 ? lo : lo & ((uint64_t(1) << unsigned(k)) - 1);
		const uint64_t sticky = dropped ? 1U : 0U;
		const uint64_t top = (k == 64 ? hi : (hi << unsigned(64 - k)) | (lo >> unsigned(k))) | sticky;
		return std::ldexp(double(top), k);
	}
};

//! A non-negative integer of any size (little-endian 64-bit limbs): the search's numbers exceed 128 bits at large D.
class Big {
public:
	Big() = default;
	explicit Big(uint64_t v) {
		if (v) {
			limbs_.push_back(v);
		}
	}
	explicit Big(const U128 &v) {
		if (v.lo || v.hi) {
			limbs_.push_back(v.lo);
		}
		if (v.hi) {
			limbs_.push_back(v.hi);
		}
	}
	bool IsZero() const {
		return limbs_.empty();
	}
	Big &operator+=(const Big &o) {
		limbs_.resize(std::max(limbs_.size(), o.limbs_.size()), 0);
		uint64_t carry = 0;
		for (size_t i = 0; i < limbs_.size(); i++) {
			limbs_[i] = AddCarry(limbs_[i], i < o.limbs_.size() ? o.limbs_[i] : 0, carry);
		}
		if (carry) {
			limbs_.push_back(carry);
		}
		return *this;
	}
	friend Big operator+(Big a, const Big &b) {
		a += b;
		return a;
	}
	//! *this - o, for *this >= o.
	Big Minus(const Big &o) const {
		Big out = *this;
		uint64_t borrow = 0;
		for (size_t i = 0; i < out.limbs_.size(); i++) {
			out.limbs_[i] = SubBorrow(out.limbs_[i], i < o.limbs_.size() ? o.limbs_[i] : 0, borrow);
		}
		out.Trim();
		return out;
	}
	Big operator*(const Big &o) const {
		Big out;
		if (IsZero() || o.IsZero()) {
			return out;
		}
		out.limbs_.assign(limbs_.size() + o.limbs_.size(), 0);
		for (size_t i = 0; i < limbs_.size(); i++) {
			uint64_t carry = 0; // the running high word, below 2^64 since (2^64 - 1)^2 + 2 (2^64 - 1) < 2^128
			for (size_t j = 0; j < o.limbs_.size(); j++) {
				uint64_t hi = 0, lo = 0, c = 0;
				Mul64(limbs_[i], o.limbs_[j], hi, lo);
				lo = AddCarry(lo, out.limbs_[i + j], c);
				hi += c;
				c = 0;
				lo = AddCarry(lo, carry, c);
				hi += c;
				out.limbs_[i + j] = lo;
				carry = hi;
			}
			out.limbs_[i + o.limbs_.size()] = carry;
		}
		out.Trim();
		return out;
	}
	Big Shl(int bits) const {
		Big out;
		if (IsZero()) {
			return out;
		}
		const auto whole = unsigned(bits) / 64U, part = unsigned(bits) % 64U;
		out.limbs_.assign(size_t(whole), 0);
		uint64_t carry = 0;
		for (uint64_t l : limbs_) {
			out.limbs_.push_back(part ? (l << part) | carry : l);
			carry = part ? l >> (64U - part) : 0;
		}
		if (carry) {
			out.limbs_.push_back(carry);
		}
		return out;
	}
	static int Compare(const Big &a, const Big &b) {
		if (a.limbs_.size() != b.limbs_.size()) {
			return a.limbs_.size() < b.limbs_.size() ? -1 : 1;
		}
		for (size_t i = a.limbs_.size(); i > 0; i--) {
			if (a.limbs_[i - 1] != b.limbs_[i - 1]) {
				return a.limbs_[i - 1] < b.limbs_[i - 1] ? -1 : 1;
			}
		}
		return 0;
	}
	//! |a - b|.
	static Big AbsDiff(const Big &a, const Big &b) {
		return Compare(a, b) >= 0 ? a.Minus(b) : b.Minus(a);
	}

private:
	void Trim() {
		while (!limbs_.empty() && limbs_.back() == 0) {
			limbs_.pop_back();
		}
	}
	std::vector<uint64_t> limbs_;
};

//! A 256-bit unsigned integer on the stack: a mass c 2^(|L| + D - |j|) is below 2^191 (c < 2^64, D <= 127) and a sum
//! of them over the completion leaves below 2^256, so the search's hot loop adds these, not Bigs.
struct U256 {
	uint64_t w[4] = {0, 0, 0, 0};

	static U256 Shifted(uint64_t c, int bits) {
		U256 out;
		const auto whole = unsigned(bits) / 64U, part = unsigned(bits) % 64U;
		out.w[whole] = c << part;
		if (part && whole + 1 < 4) {
			out.w[whole + 1] = c >> (64U - part);
		}
		return out;
	}
	U256 &operator+=(const U256 &o) {
		uint64_t carry = 0;
		for (int i = 0; i < 4; i++) {
			w[i] = AddCarry(w[i], o.w[i], carry);
		}
		return *this;
	}
	//! *this - o, for *this >= o.
	U256 &operator-=(const U256 &o) {
		uint64_t borrow = 0;
		for (int i = 0; i < 4; i++) {
			w[i] = SubBorrow(w[i], o.w[i], borrow);
		}
		return *this;
	}
	//! c v 2^shift, for a result below 2^256.
	static U256 MulShift(uint64_t c, const U128 &v, int shift) {
		uint64_t lo_hi = 0, lo_lo = 0, hi_hi = 0, hi_lo = 0, carry = 0;
		Mul64(c, v.lo, lo_hi, lo_lo);
		Mul64(c, v.hi, hi_hi, hi_lo);
		U256 out;
		out.w[0] = lo_lo;
		out.w[1] = AddCarry(lo_hi, hi_lo, carry);
		out.w[2] = hi_hi + carry;
		return out.Shl(shift);
	}
	U256 Shl(int bits) const {
		U256 out;
		const auto whole = unsigned(bits) / 64U, part = unsigned(bits) % 64U;
		for (unsigned i = whole; i < 4; i++) {
			const uint64_t lo = w[i - whole];
			const uint64_t below = (part && i > whole) ? w[i - whole - 1] >> (64U - part) : 0;
			out.w[i] = part ? (lo << part) | below : lo;
		}
		return out;
	}
	Big ToBig() const {
		Big out;
		for (int i = 3; i >= 0; i--) {
			out = out.Shl(64);
			out += Big(w[i]);
		}
		return out;
	}
};

//! Whether c_a 2^la > c_b 2^lb, exactly and without allocating: by bit length first, then one 128-bit shift.
bool KeyGreater(uint64_t ca, int la, uint64_t cb, int lb) {
	if (ca == 0 || cb == 0) {
		return ca > 0 && cb == 0;
	}
	const int ba = BitLength(ca) + la, bb = BitLength(cb) + lb;
	if (ba != bb) {
		return ba > bb;
	}
	// equal bit lengths: the exponents differ by at most 63, so the shifted one keeps the other's bit length, and
	// comparing their top 64 bits decides (the shift fills with zeros)
	return la >= lb ? (ca << unsigned(la - lb)) > cb : ca > (cb << unsigned(lb - la));
}

//! A finite double's exact value as num / den, den a power of two.
std::pair<Big, Big> ExactOf(double x) {
	int e = 0;
	const double m = std::frexp(x, &e); // x = m 2^e, 0.5 <= m < 1
	const uint64_t mant = uint64_t(std::ldexp(m, 53));
	e -= 53;
	if (e >= 0) {
		return {Big(mant).Shl(e), Big(1)};
	}
	return {Big(mant), Big(1).Shl(-e)};
}

//! A.10's settling test exactly (Selection.splitsExact): split the gap iff arc_J / 2 > max(xi low_J, eps0), with
//! low_J = (Delta_a + Delta_b) - 2 Dbar - arc_J / 2 and arc_J = span / n'.
bool SplitsExact(const Big &delta_num, const Big &denom, const Big &span, const Big &arc_den,
                 const std::pair<Big, Big> &dbar, const std::pair<Big, Big> &xi, const std::pair<Big, Big> &eps0) {
	const Big &a = span; // arc_J / 2 = a / ha (arcNum is 1 without a floor)
	const Big ha = arc_den.Shl(1);
	if (!(Big::Compare(a * eps0.second, eps0.first * ha) > 0)) {
		return false;
	}
	const Big low_d = denom * dbar.second * ha;
	// low_J = low_n / low_d with low_n = plus - minus, signed; the test is a xd low_d > xn low_n ha
	const Big plus = delta_num * dbar.second * ha;
	const Big minus = dbar.first.Shl(1) * denom * ha + a * denom * dbar.second;
	const Big lhs = a * xi.second * low_d;
	if (Big::Compare(plus, minus) >= 0) {
		return Big::Compare(lhs, xi.first * plus.Minus(minus) * ha) > 0;
	}
	// low_n < 0: the right side is -xn |low_n| ha, so the test holds unless both sides are 0
	return !lhs.IsZero() || !xi.first.IsZero();
}

//! One step of P: the cherry merged and its children's counts.
struct Step {
	Label node;
	uint64_t left, right;
};

//! The backtrack path P under LeastCount: from the stored leaves, merge each time the cherry (an internal node with
//! no internal child) of least count, ties to the least label (the heap code, Backtrack's heapOrder).
struct PathP {
	std::vector<Step> steps;
	std::unordered_map<Label, int64_t, LabelHash> tau;     //!< the step at which each internal node is merged
	std::unordered_map<Label, uint64_t, LabelHash> counts; //!< every stored leaf's and internal node's count
};

//! The merges of P in order, with the internal nodes' and leaves' counts: a min-queue of cherries by (count, label).
class Backtracker {
public:
	Backtracker(const std::vector<Leaf> &stored, PathP &out) : out_(out) {
		for (const auto &leaf : stored) {
			out_.counts[leaf.label] += leaf.count;
			for (Label x = leaf.label; x.Depth() > 0;) {
				x = x.Ancestor(1);
				out_.counts[x] += leaf.count;
				internal_[x] = true;
			}
		}
		for (const auto &kv : internal_) {
			PushIfCherry(kv.first);
		}
	}
	void Run(const Interrupted &interrupted) {
		while (!queue_.empty()) {
			if ((out_.steps.size() & 4095u) == 0 && interrupted && interrupted()) {
				throw InterruptedError();
			}
			const Label x = std::get<1>(queue_.top());
			queue_.pop();
			out_.tau[x] = int64_t(out_.steps.size());
			out_.steps.push_back(Step {x, Count(x.Child(0)), Count(x.Child(1))});
			internal_.erase(x);
			if (x.Depth() > 0) {
				PushIfCherry(x.Ancestor(1));
			}
		}
	}

private:
	uint64_t Count(const Label &x) const {
		auto it = out_.counts.find(x);
		return it == out_.counts.end() ? uint64_t(0) : it->second;
	}
	bool Internal(const Label &x) const {
		return internal_.count(x) > 0;
	}
	void PushIfCherry(const Label &x) {
		if (Internal(x) && !Internal(x.Child(0)) && !Internal(x.Child(1))) {
			queue_.emplace(Count(x.Child(0)) + Count(x.Child(1)), x);
		}
	}
	using Key = std::tuple<uint64_t, Label>;
	PathP &out_;
	std::unordered_map<Label, bool, LabelHash> internal_;
	std::priority_queue<Key, std::vector<Key>, std::greater<Key>> queue_;
};

PathP BacktrackP(const std::vector<Leaf> &stored, const Interrupted &interrupted) {
	PathP out;
	Backtracker(stored, out).Run(interrupted);
	return out;
}

//! s*'s leaves as a paving (Selection.completionOf): the stored leaves and the empty children of internal nodes.
std::vector<Label> Completion(const std::vector<Leaf> &stored, const PathP &p) {
	std::vector<Label> out;
	out.reserve(stored.size() + p.tau.size());
	for (const auto &leaf : stored) {
		out.push_back(leaf.label);
	}
	for (const auto &kv : p.tau) {
		for (unsigned bit = 0; bit < 2; bit++) {
			const Label c = kv.first.Child(bit);
			if (p.counts.count(c) == 0) { // neither internal nor stored: an empty child
				out.push_back(c);
			}
		}
	}
	return out;
}

//! The search: per state its keys on the completion leaves (c 2^|L| of the leaf L of the state holding each), and the
//! tree of s* in path order for the scores, which follow the path one merge at a time.
struct Search {
	const Histogram &h;
	const PathP &p;
	std::vector<Label> comp;
	std::vector<uint64_t> kappa;
	uint64_t n_prime, phin;
	int D;
	std::unordered_map<size_t, std::vector<std::pair<uint64_t, int>>> key;
	// the nodes: completion leaves 0 .. nc-1, then the internal node merged at step i as nc + i
	std::vector<uint64_t> node_count;
	std::vector<int> node_depth;
	std::vector<std::pair<size_t, size_t>> step_children; //!< the two children's node indices of each step

	void Index() {
		std::unordered_map<Label, size_t, LabelHash> index;
		for (size_t j = 0; j < comp.size(); j++) {
			index[comp[j]] = j;
			node_count.push_back(CountOf(comp[j]));
			node_depth.push_back(comp[j].Depth());
		}
		for (size_t i = 0; i < p.steps.size(); i++) {
			const Label x = p.steps[i].node;
			step_children.emplace_back(index.at(x.Child(0)), index.at(x.Child(1)));
			index[x] = comp.size() + i;
			node_count.push_back(CountOf(x));
			node_depth.push_back(x.Depth());
		}
	}
	uint64_t CountOf(const Label &x) const {
		auto it = p.counts.find(x);
		return it == p.counts.end() ? 0 : it->second;
	}
	//! The leaf of state t holding completion leaf j: the highest ancestor merged in the first t steps, else itself.
	Label LeafOf(size_t t, const Label &j) const {
		Label x = j;
		while (x.Depth() > 0) {
			auto it = p.tau.find(x.Ancestor(1));
			if (it == p.tau.end() || it->second >= int64_t(t)) {
				break;
			}
			x = x.Ancestor(1);
		}
		return x;
	}
	void Prep(size_t t) {
		if (key.count(t)) {
			return;
		}
		std::vector<std::pair<uint64_t, int>> k(comp.size());
		for (size_t j = 0; j < comp.size(); j++) {
			const Label lf = LeafOf(t, comp[j]);
			k[j] = {CountOf(lf), lf.Depth()};
		}
		key[t] = std::move(k);
	}
	//! n' 2^D f_t's mass on a set A of completion leaves, for every state t at once: S_0 = 2^D times the training
	//! count in A, and each merge of the path adds the merged node's term c 2^|x| V_x and takes its children's,
	//! V_x the integer volume (in depth-D cells) of A inside x. `want` sorted; the sums in its order.
	std::vector<U256> MassAlongPath(const std::vector<char> &in_a, const std::vector<size_t> &want) const {
		const size_t nc = comp.size();
		std::vector<U128> vol(node_count.size());
		U256 sum;
		for (size_t j = 0; j < nc; j++) {
			if (in_a[j]) {
				vol[j] = U128::Pow2(unsigned(D - node_depth[j]));
				sum += U256::Shifted(node_count[j], D);
			}
		}
		auto term = [&](size_t x) {
			return U256::MulShift(node_count[x], vol[x], node_depth[x]);
		};
		std::vector<U256> out;
		size_t w = 0;
		for (size_t t = 0; w < want.size(); t++) {
			for (; w < want.size() && want[w] == t; w++) {
				out.push_back(sum);
			}
			if (t >= step_children.size()) {
				break;
			}
			const size_t x = nc + t, y = step_children[t].first, z = step_children[t].second;
			vol[x] = vol[y] + vol[z];
			sum += term(x);
			sum -= term(y);
			sum -= term(z);
		}
		return out;
	}
	//! One ordered pair's Yatracos set A = {f_a > f_b}: raises each wanted state's best |phin S_t(A) - n' 2^D n_A|.
	void ScorePair(const std::vector<std::pair<uint64_t, int>> &ka, const std::vector<std::pair<uint64_t, int>> &kb,
	               const std::vector<size_t> &want, const Big &nd, const Big &bphin, std::vector<char> &in_a,
	               std::unordered_map<size_t, Big> &best) const {
		uint64_t n_a = 0;
		for (size_t j = 0; j < comp.size(); j++) {
			in_a[j] = KeyGreater(ka[j].first, ka[j].second, kb[j].first, kb[j].second) ? 1 : 0;
			n_a += in_a[j] ? kappa[j] : 0;
		}
		const auto sums = MassAlongPath(in_a, want);
		const Big nd_na = nd * Big(n_a);
		for (size_t q = 0; q < want.size(); q++) {
			const Big num = Big::AbsDiff(bphin * sums[q].ToBig(), nd_na);
			if (Big::Compare(num, best[want[q]]) > 0) {
				best[want[q]] = num;
			}
		}
	}
	//! The exact score numerators of the states `news` over the Yatracos class of `cls`: the largest, over ordered
	//! pairs of distinct states, of |phin S_t(A) - n' 2^D n_A| (Selection.score).
	std::unordered_map<size_t, Big> Score(const std::vector<size_t> &news, const std::vector<size_t> &cls,
	                                      const Interrupted &interrupted) {
		for (size_t t : cls) {
			Prep(t);
		}
		std::vector<size_t> want(news);
		std::sort(want.begin(), want.end());
		const Big nd = Big(n_prime).Shl(D), bphin(phin);
		std::unordered_map<size_t, Big> best;
		for (size_t t : want) {
			best[t] = Big();
		}
		std::vector<char> in_a(comp.size());
		for (size_t a : cls) {
			for (size_t b : cls) {
				if (a != b) {
					if (interrupted && interrupted()) {
						throw InterruptedError();
					}
					ScorePair(key[a], key[b], want, nd, bphin, in_a, best);
				}
			}
		}
		return best;
	}
};

//! Validation counts per completion leaf: a validation label goes to the completion leaf at or above it.
std::vector<uint64_t> Kappa(const std::vector<Label> &comp, const Validation &v) {
	std::unordered_map<Label, size_t, LabelHash> index;
	for (size_t j = 0; j < comp.size(); j++) {
		index[comp[j]] = j;
	}
	std::vector<uint64_t> out(comp.size(), 0);
	for (const auto &cell : v.cells) {
		for (int up = 0; up <= cell.label.Depth(); up++) {
			auto it = index.find(cell.label.Ancestor(up));
			if (it != index.end()) {
				out[it->second] += cell.count;
				break;
			}
		}
	}
	return out;
}

//! The first round: k states spaced by arc length (all of them when k exceeds the path), and both ends.
std::vector<size_t> FirstRound(const std::vector<U128> &arcs, size_t h, int k) {
	std::vector<size_t> u;
	if (size_t(k) > h) {
		for (size_t t = 0; t <= h; t++) {
			u.push_back(t);
		}
		return u;
	}
	const U128 total = arcs[h];
	for (int j = 0; j < k - 1; j++) {
		if (total.hi == 0 && total.lo == 0) {
			u.push_back(size_t(std::floor(double(j) * double(h) / double(k - 1) + 0.5)));
			continue;
		}
		const U128 target = total.Times(uint64_t(j));
		size_t t = 0;
		while (arcs[t].Times(uint64_t(k - 1)) < target) {
			t++;
		}
		u.push_back(t);
	}
	u.push_back(0);
	u.push_back(h);
	std::sort(u.begin(), u.end());
	u.erase(std::unique(u.begin(), u.end()), u.end());
	return u;
}

} // namespace

double MdeDbar(size_t states, uint64_t phin, uint64_t delta_inv) {
	if (states < 1 || phin < 1 || phin >= (uint64_t(1) << 52U) || delta_inv < 20) {
		throw Error("rp: Dbar needs at least one state, 1 <= phin < 2^52 and delta <= 1/20");
	}
	U128 sq;
	Mul64(uint64_t(states), uint64_t(states), sq.hi, sq.lo);
	const double x = sq.Times(2 * delta_inv).ToDouble(); // rounded once, as BigInteger.doubleValue
	double v = std::sqrt(std::log(x) / (2.0 * double(phin)));
	for (int i = 0; i < 4; i++) {
		v = std::nextafter(v, INFINITY);
	}
	return v;
}

namespace {

//! The settling test's fixed inputs: the scores' denominator, the arcs' (n'), and Dbar, xi, eps0 exactly.
struct Settle {
	Big denom, arc_den;
	std::pair<Big, Big> dbar, xi, eps0;
};

//! The next round: the midpoint state of each gap of U not yet settled, and the gaps' ends (Selection.search).
void SplitGaps(const std::vector<size_t> &u, std::unordered_map<size_t, Big> &num, const std::vector<U128> &arcs,
               const Settle &st, std::vector<size_t> &next, std::vector<size_t> &ends) {
	for (size_t i = 0; i + 1 < u.size(); i++) {
		const size_t a = u[i], b = u[i + 1];
		if (b - a < 2 ||
		    !SplitsExact(num[a] + num[b], st.denom, Big(arcs[b] - arcs[a]), st.arc_den, st.dbar, st.xi, st.eps0)) {
			continue;
		}
		// the first state whose arc reaches the gap's midpoint: 2 (arc - arc_a) >= span
		const U128 span = arcs[b] - arcs[a];
		size_t t = a;
		while (t + 1 < arcs.size() && (arcs[t] - arcs[a]).Times(2) < span) {
			t++;
		}
		next.push_back(std::min(std::max(t, a + 1), b - 1));
		ends.push_back(a);
		ends.push_back(b);
	}
}

void SortUnique(std::vector<size_t> &v) {
	std::sort(v.begin(), v.end());
	v.erase(std::unique(v.begin(), v.end()), v.end());
}

std::vector<U128> Arcs(const PathP &p) {
	std::vector<U128> arcs(p.steps.size() + 1);
	for (size_t i = 0; i < p.steps.size(); i++) {
		const auto &s = p.steps[i];
		U128 step;
		step.lo = s.left > s.right ? s.left - s.right : s.right - s.left;
		arcs[i + 1] = arcs[i] + step;
	}
	return arcs;
}

//! The chosen state's leaves, left to right: each stored leaf goes to its highest ancestor merged by then.
std::vector<Leaf> StateLeaves(const Search &search, size_t step) {
	std::unordered_map<Label, uint64_t, LabelHash> leaves;
	for (const auto &leaf : search.h.leaves) {
		leaves[search.LeafOf(step, leaf.label)] += leaf.count;
	}
	std::vector<Leaf> out;
	out.reserve(leaves.size());
	for (const auto &kv : leaves) {
		out.push_back(Leaf {kv.first, kv.second});
	}
	const int D = search.D;
	std::sort(out.begin(), out.end(), [D](const Leaf &x, const Leaf &y) {
		const Label sx = x.label.Shl(D - x.label.Depth()), sy = y.label.Shl(D - y.label.Depth());
		return sx < sy || (sx == sy && x.label.Depth() < y.label.Depth());
	});
	return out;
}

} // namespace

MdeExactChoice SelectMdeExact(const Histogram &h, const Validation &validation, const MdeExactParams &params,
                              const Interrupted &interrupted) {
	if (params.k < 2) {
		throw Error("rp: mde_exact needs k >= 2, not " + std::to_string(params.k));
	}
	if (validation.n == 0 || h.leaves.empty()) {
		throw Error("rp: mde_exact needs training and validation points");
	}
	const PathP p = BacktrackP(h.leaves, interrupted);
	const auto arcs = Arcs(p);
	Search search {h, p, Completion(h.leaves, p), {}, h.n, validation.n, h.paving.depth, {}, {}, {}, {}};
	search.kappa = Kappa(search.comp, validation);
	search.Index();
	const double dbar = params.dbar >= 0 ? params.dbar : MdeDbar(p.steps.size() + 1, validation.n, 20);
	const Settle st {Big(h.n).Shl(h.paving.depth) * Big(validation.n), Big(h.n), ExactOf(dbar), ExactOf(params.xi),
	                 ExactOf(params.eps0)};
	std::vector<size_t> news = FirstRound(arcs, p.steps.size(), params.k), cls = news, u;
	std::unordered_map<size_t, Big> num;
	MdeExactChoice out;
	while (!news.empty()) {
		out.rounds++;
		for (auto &kv : search.Score(news, cls, interrupted)) {
			num[kv.first] = kv.second;
		}
		u.insert(u.end(), news.begin(), news.end());
		SortUnique(u);
		std::vector<size_t> next, ends;
		SplitGaps(u, num, arcs, st, next, ends);
		SortUnique(next);
		news = next;
		cls = next;
		cls.insert(cls.end(), ends.begin(), ends.end());
		SortUnique(cls);
	}
	// theta_hat: the least exact score over U, with the Yatracos class of U; ties to the earlier state
	const auto fin = search.Score(u, u, interrupted);
	out.step = u.front();
	for (size_t t : u) {
		out.step = Big::Compare(fin.at(t), fin.at(out.step)) < 0 ? t : out.step;
	}
	out.scored = std::move(u);
	out.leaves = StateLeaves(search, out.step);
	return out;
}

} // namespace rp
