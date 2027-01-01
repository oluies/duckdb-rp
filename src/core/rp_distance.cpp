// The L1 distance between two histograms (rp_distance.hpp; NOTES.md, Section 16).
//
// A leaf at depth k with label l is the run of depth-M cells [(l - 2^k) 2^(M-k), (l - 2^k + 1) 2^(M-k)) on the
// line of depth-M cells numbered left to right, M the larger D. The leading bit dropped, every end is at most
// 2^M <= 2^127. Each histogram's leaves are disjoint runs in increasing order, so one merge of the two lists
// visits every piece. A run of m cells of a leaf with count c holds the probability c/n * m * 2^-(M-k): counts,
// n and depths, never a volume (the root volume cancels).
#include "rp_distance.hpp"
#include "rp_sum.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace rp {

namespace {

// Positions and lengths on the line of depth-M cells: unsigned 128-bit numbers, kept in a Label's (hi, lo) as a
// plain value (MSVC has no unsigned __int128; rp_core.hpp).
Label U128(uint64_t hi, uint64_t lo) {
	Label x;
	x.hi = hi;
	x.lo = lo;
	return x;
}

// The low words wrap on purpose: the wrap is the carry (borrow) into the high word.
RP_WRAPS_ON_PURPOSE Label Add(const Label &a, const Label &b) {
	const uint64_t lo = a.lo + b.lo;
	return U128(a.hi + b.hi + (lo < a.lo ? 1 : 0), lo);
}

RP_WRAPS_ON_PURPOSE Label Sub(const Label &a, const Label &b) {
	return U128(a.hi - b.hi - (a.lo < b.lo ? 1 : 0), a.lo - b.lo);
}

Label Pow2(int e) {
	return e < 64 ? U128(0, uint64_t(1) << e) : U128(uint64_t(1) << (e - 64), 0);
}

double ToDouble(const Label &x) {
	return std::ldexp(double(x.hi), 64) + double(x.lo);
}

//! A leaf as a run of depth-M cells.
struct Run {
	Label begin, end;
};

Run RunOf(const Leaf &leaf, int m) {
	const int k = leaf.Depth();
	Label offset = leaf.label; // the label without its leading bit: the leaf's index among the depth-k cells
	if (k >= 64) {
		offset.hi &= ~(uint64_t(1) << (k - 64));
	} else {
		offset.lo &= ~(uint64_t(1) << k);
	}
	const Label begin = offset.Shl(m - k);
	return Run {begin, Add(begin, Pow2(m - k))};
}

//! The probability `h` gives to `cells` depth-M cells of its leaf `leaf`.
double Mass(const Histogram &h, const Leaf &leaf, const Label &cells, int m) {
	return (double(leaf.count) / double(h.n)) * std::ldexp(ToDouble(cells), -(m - leaf.Depth()));
}

//! `who` is the SQL function, named in the errors.
void Check(const Histogram &a, const Histogram &b, const std::string &who) {
	if (!a.paving.SameBox(b.paving)) {
		throw Error(who + ": the histograms must have the same root box (dim, lo and hi)");
	}
	if (a.rule != b.rule) { // the same label is another box under another rule
		throw Error(who + ": the histograms must have the same axis rule (rule)");
	}
	if (a.n == 0 || b.n == 0) {
		throw Error(who + ": a histogram with n = 0 has no density");
	}
}

//! One histogram's walk along its runs in the finer comparison, with the part of the current leaf that no leaf of
//! the other histogram covers (a remainder, unless it is the whole leaf).
struct Side {
	const Histogram &h;
	int m;
	bool is_a;
	size_t i = 0;
	Run run {};
	Label alone = U128(0, 0); //!< cells of the current leaf outside the other histogram's leaves
	Sum alone_mass;

	Side(const Histogram &h_p, int m_p, bool is_a_p) : h(h_p), m(m_p), is_a(is_a_p) {
		if (!h.leaves.empty()) {
			run = RunOf(h.leaves[0], m);
		}
	}
	bool Done() const {
		return i >= h.leaves.size();
	}
	//! Whether the current run holds `pos` (runs are advanced as soon as they end, so pos < run.end).
	bool Holds(const Label &pos) const {
		return !Done() && !(pos < run.begin);
	}
	const Leaf &Current() const {
		return h.leaves[i];
	}
	//! Where this side next changes after `pos`: the end of its run if the run holds pos, else the run's start.
	Label Edge(const Label &pos) const {
		return Holds(pos) ? run.end : run.begin;
	}
};

//! The comparison at the finer leaf: a merge of the two run lists, calling emit(piece) for every piece.
template <class Emit>
class FinerWalk {
public:
	FinerWalk(const Histogram &a, const Histogram &b, Emit &emit)
	    : m_(std::max(a.paving.depth, b.paving.depth)), deep_(a.paving.depth >= b.paving.depth ? a : b),
	      a_(a, m_, true), b_(b, m_, false), emit_(emit) {
	}
	void Run() {
		while (!a_.Done() || !b_.Done()) {
			Step();
		}
	}

private:
	void Step() {
		const bool in_a = a_.Holds(pos_), in_b = b_.Holds(pos_);
		if (!in_a && !in_b) { // a gap in both: jump to the next run
			pos_ = Next();
			return;
		}
		const Label next = Next();
		const Label cells = Sub(next, pos_);
		if (in_a && in_b) {
			Both(cells);
		} else {
			Alone(in_a ? a_ : b_, cells);
		}
		pos_ = next;
		Advance(a_);
		Advance(b_);
	}
	//! The nearest edge of either side after pos.
	Label Next() const {
		if (a_.Done() || b_.Done()) {
			return a_.Done() ? b_.Edge(pos_) : a_.Edge(pos_);
		}
		return std::min(a_.Edge(pos_), b_.Edge(pos_));
	}
	//! Inside a leaf of each: the deeper leaf is the piece, and it ends at the next edge.
	void Both(const Label &cells) {
		const Leaf &la = a_.Current(), &lb = b_.Current();
		const bool a_deeper = la.Depth() >= lb.Depth();
		const Leaf &piece = a_deeper ? la : lb;
		const double mass_a = Mass(a_.h, la, cells, m_), mass_b = Mass(b_.h, lb, cells, m_);
		emit_(L1Piece {piece.label, piece.Depth(), (a_deeper ? a_.h : b_.h).Volume(piece), a_.h.Density(la),
		               b_.h.Density(lb), std::fabs(mass_a - mass_b), false});
	}
	void Alone(Side &s, const Label &cells) {
		s.alone = Add(s.alone, cells);
		s.alone_mass.Add(Mass(s.h, s.Current(), cells, m_));
	}
	//! The part of s's current leaf outside the other's leaves, as one piece, when the leaf ends.
	void Flush(Side &s) {
		if (s.alone.IsZero()) {
			return;
		}
		const Leaf &leaf = s.Current();
		const bool whole = s.alone == Sub(s.run.end, s.run.begin);
		const double volume = whole ? s.h.Volume(leaf) : ToDouble(s.alone) * deep_.paving.VolumeAt(m_);
		const double density = s.h.Density(leaf);
		emit_(L1Piece {leaf.label, leaf.Depth(), volume, s.is_a ? density : 0.0, s.is_a ? 0.0 : density,
		               s.alone_mass.Value(), !whole});
		s.alone = U128(0, 0);
		s.alone_mass = Sum();
	}
	void Advance(Side &s) {
		if (s.Done() || !(s.run.end == pos_)) {
			return;
		}
		Flush(s);
		s.i++;
		if (!s.Done()) {
			s.run = RunOf(s.Current(), m_);
		}
	}

	const int m_;
	const Histogram &deep_; //!< the histogram of the larger D: its paving has the volume at depth M
	Side a_, b_;
	Emit &emit_;
	Label pos_ = U128(0, 0);
};

//! The comparison at the coarser leaf: the leaves of either histogram that lie in no leaf of the other (the outer
//! leaves), each with both histograms' probability over it, calling emit(piece) for every piece.
template <class Emit>
class CoarserWalk {
public:
	CoarserWalk(const Histogram &a, const Histogram &b, Emit &emit)
	    : a_(a), b_(b), m_(std::max(a.paving.depth, b.paving.depth)), emit_(emit) {
	}
	void Run() {
		while (i_ < a_.leaves.size() || j_ < b_.leaves.size()) {
			const bool take_a = TakeA();
			const Histogram &h = take_a ? a_ : b_;
			const Leaf &leaf = take_a ? a_.leaves[i_++] : b_.leaves[j_++];
			const auto run = RunOf(leaf, m_);
			if (!outer_ || !(run.begin < outer_run_.end)) { // not inside the current outer leaf: a new piece
				Finish();
				Start(h, leaf, run);
			}
			(take_a ? mass_a_ : mass_b_).Add(double(leaf.count) / double(h.n));
		}
		Finish();
	}

private:
	//! Whether the next leaf by where it starts is a's; on a tie the shallower, which holds the other.
	bool TakeA() const {
		if (i_ >= a_.leaves.size() || j_ >= b_.leaves.size()) {
			return j_ >= b_.leaves.size();
		}
		const Leaf &la = a_.leaves[i_], &lb = b_.leaves[j_];
		const Label begin_a = RunOf(la, m_).begin, begin_b = RunOf(lb, m_).begin;
		return begin_a < begin_b || (begin_a == begin_b && la.Depth() <= lb.Depth());
	}
	void Start(const Histogram &h, const Leaf &leaf, const rp::Run &run) {
		outer_h_ = &h;
		outer_ = &leaf;
		outer_run_ = run;
		mass_a_ = Sum();
		mass_b_ = Sum();
	}
	void Finish() {
		if (!outer_) {
			return;
		}
		const double volume = outer_h_->Volume(*outer_);
		const double pa = mass_a_.Value(), pb = mass_b_.Value();
		emit_(L1Piece {outer_->label, outer_->Depth(), volume, pa / volume, pb / volume, std::fabs(pa - pb), false});
	}

	const Histogram &a_, &b_;
	const int m_;
	Emit &emit_;
	size_t i_ = 0, j_ = 0;
	const Histogram *outer_h_ = nullptr;
	const Leaf *outer_ = nullptr;
	rp::Run outer_run_ {};
	Sum mass_a_, mass_b_;
};

template <class Emit>
void Pieces(const Histogram &a, const Histogram &b, L1At at, const std::string &who, Emit emit) {
	Check(a, b, who);
	if (at == L1At::FINER) {
		FinerWalk<Emit>(a, b, emit).Run();
	} else {
		CoarserWalk<Emit>(a, b, emit).Run();
	}
}

} // namespace

L1At ParseL1At(const std::string &name, const std::string &who) {
	std::string lower(name);
	std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) { return std::tolower(ch); });
	if (lower == "finer") {
		return L1At::FINER;
	}
	if (lower == "coarser") {
		return L1At::COARSER;
	}
	throw Error(who + ": at must be 'finer' or 'coarser', not '" + name + "'");
}

double L1Distance(const Histogram &a, const Histogram &b, L1At at) {
	Sum total;
	Pieces(a, b, at, "rp_l1_distance", [&total](const L1Piece &p) { total.Add(p.contribution); });
	return total.Value();
}

std::vector<L1Piece> L1Parts(const Histogram &a, const Histogram &b, L1At at) {
	std::vector<L1Piece> out;
	out.reserve(a.leaves.size() + b.leaves.size());
	Pieces(a, b, at, "rp_l1_parts", [&out](const L1Piece &p) { out.push_back(p); });
	return out;
}

} // namespace rp
