// Core tests of the histogram: split rules, the top-down build, merging, the binary format (no DuckDB).
// Expected trees are derived by hand; the arithmetic is in the comments.
#include "check.hpp"
#include "rp_axisrule.hpp"
#include "rp_coarsen.hpp"
#include "rp_mde.hpp"
#include "rp_hist.hpp"

#include <algorithm>
#include <map>
#include <cmath>
#include <random>
#include <fstream>
#include <sstream>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

using rp::Cell;
using rp::Label;
using rp::Leaf;
using rp::Params;
using rp::Paving;
using rp::Priority;

namespace {

Params P(Priority p, double t) {
	Params params;
	params.priority = p;
	params.threshold = t;
	return params;
}

// Four points in [0,1], D = 3 (eighths):
//   0.05, 0.06 -> L L L       = 0b1000 = 8
//   0.3        -> L, R (>= .25), L (< .375) = 0b1010 = 10
//   0.9        -> R R R       = 0b1111 = 15
rp::Histogram Four(const Params &params) {
	double lo = 0, hi = 1;
	Paving p = Paving::Make(&lo, &hi, 1, 3);
	rp::CellCounts counts;
	std::vector<double> work(2);
	for (double x : {0.05, 0.9, 0.3, 0.06}) {
		Label l;
		rp::CellOf(p, &x, work.data(), &l);
		counts.Add(l);
	}
	return rp::MakeHistogram(p, params, counts.Sorted(), 0);
}

std::string LeafStr(const std::vector<Leaf> &leaves) {
	std::string s;
	for (const auto &l : leaves) {
		s += rp::ToString(l.label) + ":" + std::to_string(l.count) + " ";
	}
	return s;
}

void TestShouldSplit() {
	CHECK(rp::ShouldSplit(P(Priority::SEB, 10), 11, 100, 0));
	CHECK(!rp::ShouldSplit(P(Priority::SEB, 10), 10, 100, 0)); // strictly greater
	// SPC: the root (c = n) splits only through the n/2 term
	CHECK(rp::ShouldSplit(P(Priority::SPC, 0.001), 100, 100, 0));
	CHECK(!rp::ShouldSplit(P(Priority::SPC, 0.5), 50, 100, 1)); // 50 > 50 no; (1 - .5) * .5 = .25 <= .5
	CHECK(rp::ShouldSplit(P(Priority::SPC, 0.2), 50, 100, 1));  // .25 > .2
	CHECK(rp::ShouldSplit(P(Priority::SPC, 0.9), 51, 100, 5));  // majority
	CHECK(rp::ParsePriority("SEB") == Priority::SEB && rp::ParsePriority("spc") == Priority::SPC);
	CHECK_THROWS(rp::ParsePriority("mde"));
}

void TestBuild() {
	auto h = Four(P(Priority::SEB, 1));
	CHECK(h.n == 4 && h.cells.size() == 3);
	// SEB 1: root 4 > 1 split; node 2 (3) split; node 4 (2) split -> 8 at D (9 empty, not created); 5 (1); 3 (1)
	CHECK(LeafStr(h.leaves) == "8:2 5:1 3:1 ");
	// SEB 2: node 4 (2) is not > 2
	CHECK(LeafStr(Four(P(Priority::SEB, 2)).leaves) == "4:2 5:1 3:1 ");
	// SEB 4: the root (4) is not > 4
	CHECK(LeafStr(Four(P(Priority::SEB, 4)).leaves) == "1:4 ");
	// SPC 0.3: root (majority) split; node 2 (3 > 1) split; node 4: 2 > 2 no, (1-.5)*.25 = .125 -> leaf;
	// node 5: (1-.25)*.25 = .1875 -> leaf; node 3: (1-.25)*.5 = .375 > .3 split -> 6 empty, 7: .1875 -> leaf
	CHECK(LeafStr(Four(P(Priority::SPC, 0.3)).leaves) == "4:2 5:1 7:1 ");
	// densities integrate to 1: sum count / n
	double integral = 0;
	for (const auto &l : h.leaves) {
		integral += h.Density(l) * h.Volume(l);
	}
	CHECK(std::fabs(integral - 1) < 1e-12);
	CHECK(h.Density(h.leaves[0]) == 2.0 / (4 * 0.125)); // leaf 8 at depth 3
	// no cells: no leaves
	CHECK(rp::BuildLeaves({}, 3, P(Priority::SEB, 1)).empty());
}

void TestDensity() {
	// SEB 1 leaves of Four: 8 = [0, .125) density 4, 5 = [.25, .5) density 1, 3 = [.5, 1] density .5
	auto h = Four(P(Priority::SEB, 1));
	rp::LeafIndex index(h);
	double work[2], d = -1;
	auto at = [&](double x) {
		CHECK(rp::DensityAt(h, index, &x, work, &d));
		return d;
	};
	CHECK(at(0.0) == 4.0 && at(0.1) == 4.0);
	CHECK(at(0.125) == 0.0 && at(0.2) == 0.0); // [.125, .25) is in no leaf (empty)
	CHECK(at(0.25) == 1.0 && at(0.49) == 1.0);
	CHECK(at(0.5) == 0.5 && at(1.0) == 0.5);
	CHECK(at(1.5) == 0.0 && at(-1) == 0.0); // outside the root box
	double nan = NAN;
	CHECK(!rp::DensityAt(h, index, &nan, work, &d));
	CHECK((Label {0, 5}.Shl(1) == Label {0, 10}));
	CHECK((Label {0, 1}.Shl(64) == Label {1, 0}) && (Label {0, 3}.Shl(127).hi == (uint64_t(1) << 63)));
	CHECK((Label {0, 1}.Shl(0) == Label {0, 1}));
}

bool Near(double a, double b) {
	return std::fabs(a - b) < 1e-12;
}

void TestCoarsenHand() {
	// SEB 1 leaves 8:2 (depth 3), 5:1, 3:1, n = 4. Cherries: 4 (8 + empty 9, priority 2) first; then 2 (4 + 5,
	// priority 3); then the root (2 + 3, priority 4).
	auto h = Four(P(Priority::SEB, 1));
	auto path = rp::CoarseningPath(h, 1.0);
	CHECK(path.size() == 4);
	CHECK(path[1].merged == (Label {0, 4}) && path[2].merged == (Label {0, 2}) && path[3].merged == Label::Root());
	CHECK(path[0].n_leaves == 3 && path[1].n_leaves == 3 && path[2].n_leaves == 2 && path[3].n_leaves == 1);
	// loglik = sum c ln(c / (n v)): 2 ln 4 + 0 + ln .5 = 3 ln 2; 2 ln 2 + ln .5 = ln 2; 3 ln 1.5 + ln .5; 0
	CHECK(Near(path[0].loglik, 3 * std::log(2.0)) && Near(path[1].loglik, std::log(2.0)));
	CHECK(Near(path[2].loglik, 3 * std::log(1.5) - std::log(2.0)) && Near(path[3].loglik, 0));
	// LOO = sum (c/n)^2/v - 2c(c-1)/(v n(n-1)), n(n-1) = 12:
	// step 0: (2 - 4/1.5) + .25 + .125 = -7/24; step 1: (1 - 4/3) + .375 = 1/24; step 2: (1.125 - 2) + .125; step 3: 1
	// - 2
	CHECK(Near(path[0].loocv, -7.0 / 24) && Near(path[1].loocv, 1.0 / 24));
	CHECK(Near(path[2].loocv, -0.75) && Near(path[3].loocv, -1));
	CHECK(path[0].penalty == 3 && rp::CoarseningPath(h, 0.5)[0].penalty == 6);
	CHECK(rp::SelectStep(path, rp::SelectMethod::LOOCV) == 3);
	// loglik - m/tau, tau = 1: 3 ln 2 - 3 = -.92 (best), ln 2 - 3, .52 - 2, 0 - 1
	CHECK(rp::SelectStep(path, rp::SelectMethod::PENALISED) == 0);
	CHECK(LeafStr(rp::SelectHistogram(h, rp::SelectMethod::LOOCV, 1.0).leaves) == "1:4 ");
	CHECK(LeafStr(rp::SelectHistogram(h, rp::SelectMethod::PENALISED, 1.0).leaves) == LeafStr(h.leaves));
	auto two = rp::CoarsenTo(h, path, 2);
	CHECK(LeafStr(two.leaves) == "2:3 3:1 ");
	CHECK(rp::ParseSelectMethod("PENALIZED") == rp::SelectMethod::PENALISED);
	CHECK_THROWS(rp::ParseSelectMethod("mde"));
	CHECK_THROWS(rp::CoarseningPath(h, 0));
	// SPC priorities: 4: (1 - 2/4)/4 = .125, then 2: (1 - 3/4)/2 = .125 -> a tie on priority, but 2 is not a
	// cherry until 4 is merged, so 4 then 2 then the root
	auto spc = rp::CoarseningPath(Four(P(Priority::SPC, 0.3)), 1.0);
	CHECK(spc.back().n_leaves == 1 && spc.back().merged == Label::Root());
}

void TestCoarsenRandom() {
	// 2000 2D points: the path is monotone, ends at the root, merges every ancestor of the leaves once, and the
	// incremental scores equal a recomputation on the coarsened histogram
	double lo[2] = {0, 0}, hi[2] = {1, 1};
	Paving p = Paving::Make(lo, hi, 2, 20);
	std::mt19937_64 rng(3);
	std::normal_distribution<double> g(0.5, 0.12);
	rp::CellCounts counts;
	double x[2], work[4];
	for (int i = 0; i < 2000; i++) {
		x[0] = std::min(1.0, std::max(0.0, g(rng)));
		x[1] = std::min(1.0, std::max(0.0, g(rng) * g(rng) * 2));
		Label l;
		rp::CellOf(p, x, work, &l);
		counts.Add(l);
	}
	auto h = rp::MakeHistogram(p, P(Priority::SEB, 15), counts.Sorted(), 0);
	auto path = rp::CoarseningPath(h, 2.0);
	CHECK(path.back().n_leaves == 1 && path.back().merged == Label::Root());
	std::vector<Label> merged;
	for (size_t i = 1; i < path.size(); i++) {
		CHECK(path[i].n_leaves <= path[i - 1].n_leaves);
		merged.push_back(path[i].merged);
	}
	std::sort(merged.begin(), merged.end());
	CHECK(std::adjacent_find(merged.begin(), merged.end()) == merged.end()); // each merged once
	size_t ancestors = 0;                                                    // distinct strict ancestors of leaves
	{
		std::vector<Label> all;
		for (const auto &leaf : h.leaves) {
			for (Label a = leaf.label.Ancestor(1); a.lo || a.hi; a = a.Ancestor(1)) {
				all.push_back(a);
			}
		}
		std::sort(all.begin(), all.end());
		ancestors = size_t(std::unique(all.begin(), all.end()) - all.begin());
	}
	CHECK(merged.size() == ancestors);
	for (auto m : {rp::SelectMethod::LOOCV, rp::SelectMethod::PENALISED}) {
		auto streamed = rp::SelectHistogram(h, m, 2.0);
		auto stored = rp::CoarsenTo(h, path, rp::SelectStep(path, m));
		CHECK(LeafStr(streamed.leaves) == LeafStr(stored.leaves));
	}
	for (size_t k : {size_t(0), path.size() / 3, path.size() / 2, path.size() - 1}) {
		auto c = rp::CoarsenTo(h, path, k);
		rp::CheckLeaves(c.cells, c.leaves, 20);
		auto again = rp::CoarseningPath(c, 2.0)[0];
		CHECK(again.n_leaves == path[k].n_leaves);
		CHECK(std::fabs(again.loglik - path[k].loglik) < 1e-9 * std::max(1.0, std::fabs(again.loglik)));
		CHECK(std::fabs(again.loocv - path[k].loocv) < 1e-12);
	}
}

bool SameHistogram(const rp::Histogram &a, const rp::Histogram &b);

void TestMergeHistograms() {
	// Four split into {0.05, 0.9} and {0.3, 0.06}: merged cells and leaves equal the histogram of all four
	double lo = 0, hi = 1;
	Paving p = Paving::Make(&lo, &hi, 1, 3);
	auto make = [&](std::vector<double> xs, uint64_t skipped) {
		rp::CellCounts c;
		for (double x : xs) {
			Label l;
			double work[2];
			rp::CellOf(p, &x, work, &l);
			c.Add(l);
		}
		return rp::MakeHistogram(p, P(Priority::SEB, 1), c.Sorted(), skipped);
	};
	auto all = Four(P(Priority::SEB, 1));
	all.skipped = 3;
	auto merged = rp::MergeHistograms(make({0.05, 0.9}, 1), make({0.3, 0.06}, 2));
	CHECK(SameHistogram(merged, all));
	// a selection on an input is dropped: the merged tree is the threshold tree again
	auto coarse = make({0.05, 0.9}, 1);
	coarse.leaves = {Leaf {Label::Root(), 2}};
	CHECK(SameHistogram(rp::MergeHistograms(coarse, make({0.3, 0.06}, 2)), all));
	double lo2 = 0, hi2 = 2;
	auto other = rp::MakeHistogram(Paving::Make(&lo2, &hi2, 1, 3), P(Priority::SEB, 1), {}, 0);
	CHECK_THROWS(rp::MergeHistograms(all, other));
	auto spc = rp::MakeHistogram(p, P(Priority::SPC, 1), {}, 0);
	CHECK_THROWS(rp::MergeHistograms(all, spc));
}

void TestHugeVolume() {
	// a root box of volume 4e307 and 8 points: density (8/8) / 4e307 = 2.5e-308, not 0 from n * volume = inf
	double lo = 0, hi = 4e307;
	auto h = rp::MakeHistogram(Paving::Make(&lo, &hi, 1, 1), P(Priority::SEB, 100), {Cell {Label {0, 2}, 8}}, 0);
	CHECK(h.leaves.size() == 1 && h.Density(h.leaves[0]) > 2.49e-308 && h.Density(h.leaves[0]) < 2.51e-308);
	// [0, 1e307], 50 + 50 points in the two halves: finite loglik and LOO all along the path
	double hi2 = 1e307;
	auto h2 = rp::MakeHistogram(Paving::Make(&lo, &hi2, 1, 1), P(Priority::SEB, 10),
	                            {Cell {Label {0, 2}, 50}, Cell {Label {0, 3}, 50}}, 0);
	auto path = rp::CoarseningPath(h2, 1.0);
	CHECK(path.size() == 2);
	for (const auto &s : path) {
		CHECK(std::isfinite(s.loglik) && std::isfinite(s.loocv));
	}
	// root: 100 ln(1 / 1e307); halves: 2 * 50 ln(0.5 / 5e306): equal
	CHECK(std::fabs(path[1].loglik - 100 * std::log(1e-307)) < 1e-9 * std::fabs(path[1].loglik));
}

void TestMergeOrder() {
	// counts merged in any split and order give the same sorted cells
	std::mt19937_64 rng(7);
	std::uniform_int_distribution<uint64_t> lab(8, 15);
	std::vector<Label> labels(1000);
	for (auto &l : labels) {
		l = Label {0, lab(rng)};
	}
	rp::CellCounts all;
	for (const auto &l : labels) {
		all.Add(l);
	}
	rp::CellCounts a, b, c;
	for (size_t i = 0; i < labels.size(); i++) {
		(i % 3 == 0 ? a : i % 3 == 1 ? b : c).Add(labels[i]);
	}
	c.skipped = 5;
	b.Merge(c);
	a.Merge(b);
	auto x = all.Sorted(), y = a.Sorted();
	CHECK(x.size() == y.size() && a.skipped == 5);
	CHECK(std::equal(x.begin(), x.end(), y.begin(),
	                 [](const Cell &p, const Cell &q) { return p.label == q.label && p.count == q.count; }));
}

bool SameHistogram(const rp::Histogram &a, const rp::Histogram &b) {
	auto same_cells = std::equal(a.cells.begin(), a.cells.end(), b.cells.begin(), b.cells.end(),
	                             [](const Cell &p, const Cell &q) { return p.label == q.label && p.count == q.count; });
	auto same_leaves =
	    std::equal(a.leaves.begin(), a.leaves.end(), b.leaves.begin(), b.leaves.end(),
	               [](const Leaf &p, const Leaf &q) { return p.label == q.label && p.count == q.count; });
	return same_cells && same_leaves && a.n == b.n && a.skipped == b.skipped && a.paving.SameGeometry(b.paving) &&
	       a.params.priority == b.params.priority && a.params.threshold == b.params.threshold;
}

rp::Histogram Deser(const std::string &blob) {
	return rp::Deserialize(reinterpret_cast<const uint8_t *>(blob.data()), blob.size());
}

void TestFormat() {
	auto h = Four(P(Priority::SPC, 0.3));
	h.skipped = 3;
	const std::string blob = rp::Serialize(h);
	// header: "RPHG", version 1, priority 1 (spc), reserved 0, dim 1 (LE), depth 3 (LE)
	CHECK(blob.compare(0, 4, "RPHG") == 0);
	CHECK(blob[4] == 1 && blob[5] == 1 && blob[6] == 0 && blob[7] == 0);
	CHECK(blob[8] == 1 && blob[9] == 0 && blob[12] == 3 && blob[13] == 0);
	// 40 header + 2*8 box + 8 + 3*24 cells + 8 + 3*24 leaves
	CHECK(blob.size() == 40 + 16 + 8 + 72 + 8 + 72);
	CHECK(SameHistogram(Deser(blob), h));
	CHECK(rp::Serialize(Deser(blob)) == blob);
	// every truncation and a trailing byte fail cleanly
	for (size_t len = 0; len < blob.size(); len++) {
		CHECK_THROWS(Deser(blob.substr(0, len)));
	}
	CHECK_THROWS(Deser(blob + '\0'));
	std::string bad = blob;
	bad[0] = 'X';
	CHECK_THROWS(Deser(bad));
	bad = blob;
	bad[4] = 2; // version
	CHECK_THROWS(Deser(bad));
}

void TestCorruption() {
	// random byte flips either throw rp::Error or give a histogram that passes the checks (no crash under ASan)
	const std::string blob = rp::Serialize(Four(P(Priority::SEB, 1)));
	std::mt19937_64 rng(11);
	int rejected = 0;
	for (int trial = 0; trial < 2000; trial++) {
		std::string b = blob;
		b[rng() % b.size()] ^= uint8_t(1u << (rng() % 8));
		rp::Histogram h;
		try {
			h = Deser(b);
		} catch (const rp::Error &) {
			rejected++; // only a rejection by the reader counts
			continue;
		}
		// accepted: it must be a valid histogram, so a throw here is a test failure, not a rejection
		bool valid = true;
		try {
			rp::Validate(h);
		} catch (const rp::Error &) {
			valid = false;
		}
		CHECK(valid);
	}
	CHECK(rejected > 1000);
	// leaves that do not partition the cells are rejected
	auto h = Four(P(Priority::SEB, 1));
	auto leaves = h.leaves;
	std::swap(leaves[0], leaves[1]);
	CHECK_THROWS(rp::CheckLeaves(h.cells, leaves, 3));
	leaves = h.leaves;
	leaves.pop_back();
	CHECK_THROWS(rp::CheckLeaves(h.cells, leaves, 3));
	// overlapping leaves whose counts still add up: leaf 2 then the root, over cells 2 and 3 (D = 1)
	std::vector<Cell> two {Cell {Label {0, 2}, 1}, Cell {Label {0, 3}, 1}};
	CHECK_THROWS(rp::CheckLeaves(two, {Leaf {Label {0, 2}, 1}, Leaf {Label::Root(), 1}}, 1));
	rp::CheckLeaves(two, {Leaf {Label {0, 2}, 1}, Leaf {Label {0, 3}, 1}}, 1); // siblings are fine
	// counts that wrap around 64 bits are rejected, in validation and in merging
	rp::Histogram wrap;
	double lo1 = 0, hi1 = 1;
	wrap.paving = Paving::Make(&lo1, &hi1, 1, 1);
	wrap.cells = {Cell {Label {0, 2}, UINT64_MAX}, Cell {Label {0, 3}, 2}};
	wrap.leaves = {Leaf {Label {0, 2}, UINT64_MAX}, Leaf {Label {0, 3}, 2}};
	wrap.n = 1;
	CHECK_THROWS(rp::Validate(wrap));
	auto big = rp::MakeHistogram(Paving::Make(&lo1, &hi1, 1, 0), P(Priority::SEB, 1),
	                             {Cell {Label::Root(), uint64_t(1) << 63}}, 0);
	CHECK_THROWS(rp::MergeHistograms(big, big));
	// F2: a label-0 leaf after a valid one at D = 127 is rejected, not shifted by 64 bits (UBSan aborts otherwise)
	Label deep = Label::Root();
	for (int i = 0; i < 127; i++) {
		deep = deep.Child(0);
	}
	CHECK_THROWS(rp::CheckLeaves({Cell {deep, 1}}, {Leaf {deep, 1}, Leaf {Label {0, 0}, 1}}, 127));
}

void TestValidateTree() {
	// the tree alone, without the cells (rp_density reads no cells): a valid tree passes with no cells at all
	auto h = Four(P(Priority::SEB, 1));
	h.cells.clear();
	rp::ValidateTree(h);
	// leaf counts must sum to n
	auto t = h;
	t.n++;
	CHECK_THROWS(rp::ValidateTree(t));
	// leaves out of order or missing are caught by the sum or the order
	t = h;
	std::swap(t.leaves[0], t.leaves[1]);
	CHECK_THROWS(rp::ValidateTree(t));
	// overlapping leaves whose counts add up to n: leaf 2 then the root (D = 1)
	double lo1 = 0, hi1 = 1;
	rp::Histogram o;
	o.paving = Paving::Make(&lo1, &hi1, 1, 1);
	o.leaves = {Leaf {Label {0, 2}, 1}, Leaf {Label::Root(), 1}};
	o.n = 2;
	CHECK_THROWS(rp::ValidateTree(o));
	o.leaves = {Leaf {Label {0, 2}, 1}, Leaf {Label {0, 3}, 1}}; // siblings are fine
	rp::ValidateTree(o);
	// a NaN threshold, an empty leaf, counts that wrap around 64 bits, n beyond BIGINT
	t = o;
	t.params.threshold = std::nan("");
	CHECK_THROWS(rp::ValidateTree(t));
	t = o;
	t.leaves[0].count = 0;
	t.n = 1;
	CHECK_THROWS(rp::ValidateTree(t));
	t = o;
	t.leaves = {Leaf {Label {0, 2}, UINT64_MAX}, Leaf {Label {0, 3}, 2}};
	t.n = 1;
	CHECK_THROWS(rp::ValidateTree(t));
	t = o;
	t.leaves = {Leaf {Label {0, 2}, uint64_t(1) << 63}};
	t.n = uint64_t(1) << 63;
	CHECK_THROWS(rp::ValidateTree(t));
}

//! Cells of `c` as (label, count) pairs, for comparing two CellCounts.
std::vector<std::pair<uint64_t, uint64_t>> Pairs(const rp::CellCounts &c) {
	std::vector<std::pair<uint64_t, uint64_t>> out;
	for (const auto &cell : c.Sorted()) {
		out.emplace_back(cell.label.lo, cell.count);
	}
	return out;
}

void TestCellCountsBytes() {
	// what rp_histogram counts against memory_limit: 0 when empty, growing with the distinct cells, 2^D counters once
	// dense, deep labels by node, and tables kept by Absorb moving with them
	rp::CellCounts empty(10);
	CHECK(empty.Bytes() == 0);
	rp::CellCounts flat(40);
	size_t before = 0;
	for (uint64_t i = 0; i < 100000; i++) {
		flat.Add(Label {0, (uint64_t(1) << 40U) + i * 7919});
		CHECK(flat.Bytes() >= before);
		before = flat.Bytes();
	}
	CHECK(flat.Bytes() >= 100000 * 16 && flat.Bytes() <= 100000 * 16 * 4); // 80% load at most, doubling
	rp::CellCounts dense(12, 1);
	dense.Add(Label {0, (uint64_t(1) << 12U) + 5});
	CHECK(dense.IsDense() && dense.Bytes() == (size_t(1) << 12U) * sizeof(uint64_t));
	rp::CellCounts deep(100);
	for (uint64_t i = 0; i < 1000; i++) {
		deep.Add(Label {uint64_t(1) << 36U, i});
	}
	CHECK(deep.Bytes() >= 1000 * rp::CellCounts::kMapNodeBytes);
	rp::CellCounts a(40), b(40);
	for (uint64_t i = 0; i < 5000; i++) {
		a.Add(Label {0, (uint64_t(1) << 40U) + i});
		b.Add(Label {0, (uint64_t(1) << 40U) + i + 5000});
	}
	const size_t sum = a.Bytes() + b.Bytes();
	a.Absorb(std::move(b));
	CHECK(a.HasParts() && a.Bytes() == sum && b.Bytes() == 0);
}

void TestDenseCounts() {
	// labels of depth 12 (4096 cells), 20000 draws, some cells hit many times
	const int depth = 12;
	std::mt19937_64 rng(13);
	std::uniform_int_distribution<uint64_t> idx(0, (uint64_t(1) << depth) - 1);
	std::vector<Label> labels(20000);
	for (auto &l : labels) {
		const uint64_t i = idx(rng) % 512 < 64 ? idx(rng) % 8 : idx(rng); // a few hot cells
		l = Label {0, (uint64_t(1) << depth) + i};
	}
	rp::CellCounts sparse;          // never dense
	rp::CellCounts dense(depth, 1); // dense from the first cell
	rp::CellCounts adaptive(depth); // switches at 4096 / 8 = 512 distinct cells
	for (const auto &l : labels) {
		sparse.Add(l);
		dense.Add(l);
		adaptive.Add(l);
	}
	CHECK(!sparse.IsDense() && dense.IsDense() && adaptive.IsDense());
	CHECK(Pairs(sparse) == Pairs(dense) && Pairs(sparse) == Pairs(adaptive));
	CHECK(sparse.Distinct() == dense.Distinct() && sparse.Distinct() == adaptive.Distinct());
	// a state that stays small stays a map
	rp::CellCounts small(depth);
	for (int i = 0; i < 100; i++) {
		small.Add(labels[size_t(i)]);
	}
	CHECK(!small.IsDense());

	// merges in every combination of modes give the same cells, in any split
	for (int mode = 0; mode < 4; mode++) {
		rp::CellCounts a(depth, mode & 1 ? 1 : UINT64_MAX), b(depth, mode & 2 ? 1 : UINT64_MAX);
		for (size_t i = 0; i < labels.size(); i++) {
			(i % 3 ? a : b).Add(labels[i]);
		}
		a.skipped = 2;
		b.skipped = 3;
		a.Merge(b);
		CHECK(Pairs(a) == Pairs(sparse) && a.skipped == 5 && a.Distinct() == sparse.Distinct());
	}
	// a map that reaches the threshold through a merge becomes an array
	rp::CellCounts m1(depth), m2(depth);
	for (size_t i = 0; i < 300; i++) {
		m1.Add(Label {0, (uint64_t(1) << depth) + i});
		m2.Add(Label {0, (uint64_t(1) << depth) + 300 + i});
	}
	CHECK(!m1.IsDense() && !m2.IsDense());
	m1.Merge(m2);
	CHECK(m1.IsDense() && m1.Distinct() == 600);

	// beyond the cap a state is never dense
	rp::CellCounts deep(rp::CellCounts::kDenseMaxDepth + 1, 1);
	deep.Add(Label {0, uint64_t(1) << (rp::CellCounts::kDenseMaxDepth + 1)});
	CHECK(!deep.IsDense());

	// a label that is not at the state's depth is rejected, not written out of bounds
	rp::CellCounts d3(3, 1);
	d3.Add(Label {0, 8});
	CHECK(d3.IsDense());
	CHECK_THROWS(d3.Add(Label {0, 16}));
	CHECK_THROWS(d3.Add(Label {0, 7}));
	CHECK_THROWS(d3.Add(Label {1, 8}));
}

void TestCountOverflow() {
	// a count doubled by merging a state into itself reaches 2^63; one more doubling would wrap to 0 and throws,
	// in both modes. So does skipped.
	const int depth = 4;
	for (uint64_t dense_from : {uint64_t(1), UINT64_MAX}) {
		rp::CellCounts c(depth, dense_from);
		c.Add(Label {0, 16});
		for (int i = 0; i < 63; i++) {
			rp::CellCounts copy = c;
			c.Merge(copy);
		}
		CHECK(c.Sorted().size() == 1 && c.Sorted()[0].count == uint64_t(1) << 63);
		rp::CellCounts copy = c;
		CHECK_THROWS(c.Merge(copy));
		rp::CellCounts a(depth, dense_from), b(depth, dense_from);
		a.skipped = UINT64_MAX;
		b.skipped = 1;
		CHECK_THROWS(a.Merge(b));
	}
}

void TestFlatMap() {
	// against std::map, through many growths: keys at one depth (60), as the labels of a histogram are
	std::mt19937_64 rng(17);
	rp::FlatMap64 flat;
	std::map<uint64_t, uint64_t> ref;
	for (int i = 0; i < 200000; i++) {
		const uint64_t key = (uint64_t(1) << 60) + (rng() >> 4) % 50000; // many repeats
		flat[key]++;
		ref[key]++;
	}
	CHECK(flat.size() == ref.size());
	std::map<uint64_t, uint64_t> seen;
	flat.ForEach([&seen](uint64_t k, uint64_t c) { seen[k] = c; });
	CHECK(seen == ref);
	flat.clear();
	CHECK(flat.size() == 0);
}

void TestFlatMapErase() {
	rp::FlatMap64 empty;
	CHECK(empty.Find(5) == nullptr && !empty.Erase(5));
	// key 0 marks an empty slot: never present, so Find(0) is nullptr and Erase(0) false, the table unchanged
	rp::FlatMap64 zero;
	zero[7] = 1;
	CHECK(zero.Find(0) == nullptr && !zero.Erase(0) && !zero.Erase(0));
	CHECK(zero.size() == 1 && zero.Find(7) && *zero.Find(7) == 1);
	// against std::map. At most 11 keys keeps the table at 16 slots (operator[] grows before it looks, at 12 present),
	// so probe runs collide and wrap past the end often: where backward-shift deletion goes wrong if it is wrong.
	std::mt19937_64 rng(23);
	rp::FlatMap64 flat;
	std::map<uint64_t, uint64_t> ref;
	bool same = true;
	for (uint64_t i = 1; i <= 100000; i++) {
		const uint64_t key = 1 + rng() % 11;
		const uint64_t op = rng() % 3;
		if (op == 0) {
			flat[key] = i;
			ref[key] = i;
		} else if (op == 1) {
			same = same && flat.Erase(key) == (ref.erase(key) == 1);
		} else {
			const uint64_t *found = flat.Find(key);
			auto it = ref.find(key);
			same = same && (found == nullptr) == (it == ref.end()) && (found == nullptr || *found == it->second);
		}
		same = same && flat.size() == ref.size();
	}
	CHECK(same);
	// many keys after Reserve: erase every other one; the rest are still found, the erased ones are not
	rp::FlatMap64 big;
	big.Reserve(50000);
	for (uint64_t k = 1; k <= 50000; k++) {
		big[k * 7919] = k;
	}
	bool erased = true, found = big.size() == 50000;
	for (uint64_t k = 1; k <= 50000; k += 2) {
		erased = erased && big.Erase(k * 7919);
	}
	for (uint64_t k = 1; k <= 50000; k++) {
		const uint64_t *f = big.Find(k * 7919);
		found = found && (k % 2 == 1 ? f == nullptr : f != nullptr && *f == k);
	}
	CHECK(erased && found && big.size() == 25000);
	// erase all but a few, which shrinks the table many times: the survivors are still found
	bool kept = true;
	for (uint64_t k = 2; k <= 50000; k += 2) {
		if (k % 1000 != 0) {
			kept = kept && big.Erase(k * 7919);
		}
	}
	for (uint64_t k = 1; k <= 50000; k++) {
		const uint64_t *f = big.Find(k * 7919);
		kept = kept && (k % 1000 == 0 ? f != nullptr && *f == k : f == nullptr);
	}
	CHECK(kept && big.size() == 50);
}

//! The coarsening path by brute force: at every step every cherry is found again and the least one merged
//! (priority, then its leftmost depth-D cell, then its label), and loglik and LOO-CV are summed afresh over the
//! current leaves. It shares nothing with rp's Coarsener. `scale` gets each step's sum of |LOO-CV term|, and `snaps`
//! the leaves after every kSnapEvery-th step (0 included). Deep SPC
//! trees have terms near 1e25 that cancel to O(1), and rp keeps LOO-CV as a running sum along the path, exact to about
//! eps times the largest terms it has carried so far (test/ephyra/NOTES.md, p1:path_step): the tolerance follows that.
constexpr size_t kSnapEvery = 50;
std::vector<rp::PathStep> NaivePath(const rp::Histogram &h, std::vector<double> &scale,
                                    std::vector<std::map<Label, uint64_t>> &snaps) {
	std::map<Label, uint64_t> leaves;
	for (const auto &l : h.leaves) {
		leaves[l.label] = l.count;
	}
	const int D = h.paving.depth;
	const double n = double(h.n);
	auto has_leaf_below = [&leaves](const Label &c) { // c itself or a descendant is a leaf
		for (const auto &kv : leaves) {
			if (kv.first.Depth() >= c.Depth() && kv.first.Ancestor(kv.first.Depth() - c.Depth()) == c) {
				return true;
			}
		}
		return false;
	};
	auto step = [&](int64_t i, Label merged) {
		double loglik = 0, loocv = 0, size = 0;
		for (const auto &kv : leaves) {
			const double c = double(kv.second), v = h.paving.VolumeAt(kv.first.Depth());
			loglik += c * (std::log(c) - std::log(n) - std::log(v));
			const double a = (c / n) * (c / n) / v, b = 2 * (c / n) * ((c - 1) / (n - 1)) / v;
			loocv += a - b;
			size += a + b;
		}
		scale.push_back(size);
		if (size_t(i) % kSnapEvery == 0) {
			snaps.push_back(leaves);
		}
		return rp::PathStep {i, int64_t(leaves.size()), loglik, 0.0, loocv, merged};
	};
	std::vector<rp::PathStep> path {step(0, Label::Root())};
	for (int64_t i = 1;; i++) {
		bool any = false;
		double best_priority = 0;
		Label best, best_start;
		uint64_t best_count = 0;
		for (const auto &kv : leaves) {
			if (kv.first.Depth() == 0) {
				continue;
			}
			const Label p = kv.first.Ancestor(1);
			uint64_t count = 0;
			bool cherry = leaves.count(p) == 0;
			for (unsigned bit = 0; bit < 2 && cherry; bit++) {
				auto it = leaves.find(p.Child(bit));
				count += it != leaves.end() ? it->second : 0;
				cherry = it != leaves.end() || !has_leaf_below(p.Child(bit));
			}
			if (!cherry) {
				continue;
			}
			const double priority = h.params.priority == Priority::SEB
			                            ? double(count)
			                            : (1.0 - double(count) / n) * std::ldexp(1.0, -p.Depth());
			const Label start = p.Shl(D - p.Depth());
			const bool better =
			    !any || priority < best_priority ||
			    (priority == best_priority && (start < best_start || (start == best_start && p < best)));
			if (better) {
				any = true;
				best_priority = priority;
				best = p;
				best_start = start;
				best_count = count;
			}
		}
		if (!any) {
			return path;
		}
		leaves.erase(best.Child(0));
		leaves.erase(best.Child(1));
		leaves[best] = best_count;
		path.push_back(step(i, best));
	}
}

void TestSelectShortcuts() {
	// SelectHistogram returns the input when the best step is 0 and pass 1's leaves when it is the last, without a
	// replay; every case must equal CoarsenTo at SelectStep, and the three cases (0, last, between) must all occur
	std::mt19937_64 rng(31);
	std::normal_distribution<double> g(0.5, 0.15);
	std::uniform_real_distribution<double> u(0.0, 1.0);
	bool at0 = false, atLast = false, between = false, same = true;
	for (int rep = 0; rep < 12; rep++) {
		double lo[2] = {0, 0}, hi[2] = {1, 1};
		Paving pav = Paving::Make(lo, hi, 2, 16);
		rp::CellCounts counts;
		double x[2], work[4];
		for (int i = 0; i < 200 + 150 * rep; i++) {
			x[0] = rep % 2 ? u(rng) : std::min(1.0, std::max(0.0, g(rng)));
			x[1] = rep % 2 ? u(rng) : std::min(1.0, std::max(0.0, g(rng)));
			Label l;
			rp::CellOf(pav, x, work, &l);
			counts.Add(l);
		}
		auto h = rp::MakeHistogram(pav, P(Priority::SEB, 3 + rep % 4), counts.Sorted(), 0);
		for (double tau : {1e-6, 0.5, 2.0, 1e9}) {
			const auto path = rp::CoarseningPath(h, tau);
			for (auto m : {rp::SelectMethod::LOOCV, rp::SelectMethod::PENALISED}) {
				const size_t k = rp::SelectStep(path, m);
				at0 = at0 || k == 0;
				atLast = atLast || k + 1 == path.size();
				between = between || (k > 0 && k + 1 < path.size());
				same =
				    same && LeafStr(rp::SelectHistogram(h, m, tau).leaves) == LeafStr(rp::CoarsenTo(h, path, k).leaves);
			}
		}
	}
	CHECK(same);
	CHECK(at0 && atLast && between);
}

//! getMDE by brute force: every candidate's density on every depth-D cell (each cell lies in one leaf of each
//! candidate, or none), so the Yatracos sets and their integrals need no atoms. Shares only LeavesAt with rp.
std::vector<double> NaiveMdeDeltas(const rp::Histogram &h, const std::vector<rp::PathStep> &path,
                                   const std::vector<size_t> &steps, const rp::Validation &v) {
	const int D = h.paving.depth;
	const auto cands = rp::LeavesAt(h, path, steps);
	const size_t k = steps.size(), cells = size_t(1) << D;
	std::vector<double> dens(cells * k, 0.0), w(cells, 0.0);
	for (size_t t = 0; t < k; t++) {
		for (const auto &leaf : cands[t]) {
			const int below = D - leaf.label.Depth();
			const uint64_t first = (leaf.label.lo << below) - cells;
			for (uint64_t c = first; c < first + (uint64_t(1) << below); c++) {
				dens[c * k + t] = h.Density(leaf);
			}
		}
	}
	for (const auto &cell : v.cells) {
		w[cell.label.lo - cells] = double(cell.count) / double(v.n);
	}
	const double vol = h.paving.VolumeAt(D);
	std::vector<double> deltas(k, 0.0);
	for (size_t i = 0; i < k; i++) {
		for (size_t j = 0; j < k; j++) {
			if (i == j) {
				continue;
			}
			std::vector<double> integral(k, 0.0);
			double mass = 0;
			for (size_t c = 0; c < cells; c++) {
				if (dens[c * k + i] > dens[c * k + j]) {
					for (size_t t = 0; t < k; t++) {
						integral[t] += vol * dens[c * k + t];
					}
					mass += w[c];
				}
			}
			for (size_t t = 0; t < k; t++) {
				deltas[t] = std::max(deltas[t], std::fabs(integral[t] - mass));
			}
		}
	}
	return deltas;
}

void TestMde() {
	// MdeDeltas against the per-cell brute force on random states, and SelectMde against getMDE written out over
	// it; 2-D mixtures at D = 10 (1,024 cells), validation points partly outside the box
	std::mt19937_64 rng(37);
	std::normal_distribution<double> g(0.0, 1.0);
	std::uniform_real_distribution<double> u(0.0, 1.0);
	bool deltas_same = true, choice_same = true;
	int chosen_between = 0;
	for (int rep = 0; rep < 8; rep++) {
		double lo[2] = {0, 0}, hi[2] = {1, 1};
		Paving pav = Paving::Make(lo, hi, 2, 10);
		auto draw = [&](double *x) {
			const int c = int(u(rng) * 3);
			x[0] = (c == 0 ? 0.3 : c == 1 ? 0.7 : 0.5) + 0.08 * g(rng);
			x[1] = (c == 0 ? 0.3 : c == 1 ? 0.6 : 0.8) + 0.08 * g(rng);
		};
		rp::CellCounts train, val;
		double x[2], work[4];
		Label l;
		for (int i = 0; i < 800 + 200 * rep; i++) {
			draw(x);
			if (rp::CellOf(pav, x, work, &l)) {
				train.Add(l);
			}
		}
		rp::Validation v;
		for (int i = 0; i < 400 + 100 * rep; i++, v.n++) {
			draw(x);
			if (rp::CellOf(pav, x, work, &l)) {
				val.Add(l);
			}
		}
		v.cells = val.Sorted();
		auto h = rp::MakeHistogram(pav, P(Priority::SEB, 2 + rep % 3), train.Sorted(), 0);
		const auto path = rp::CoarseningPath(h, 1.0);
		const size_t last = path.size() - 1;
		for (int trial = 0; trial < 4; trial++) {
			std::set<size_t> pick;
			while (pick.size() < 5) {
				pick.insert(size_t(u(rng) * double(last + 1)) % (last + 1));
			}
			const std::vector<size_t> steps(pick.rbegin(), pick.rend());
			const auto ours = rp::MdeDeltas(h, path, steps, v), naive = NaiveMdeDeltas(h, path, steps, v);
			for (size_t t = 0; t < steps.size(); t++) {
				deltas_same = deltas_same && std::fabs(ours[t] - naive[t]) < 1e-12;
			}
		}
		// getMDE over the brute-force deltas
		auto leaves = [&path](size_t s) {
			return path[std::min(s, path.size() - 1)].n_leaves;
		};
		auto round = [&](size_t largest, int64_t stop, int64_t k) {
			const int64_t stop_index = leaves(largest) - stop, step = std::max<int64_t>(stop_index / (k - 1), 1);
			const int64_t lim = std::min(stop_index, leaves(largest) - 1);
			std::set<size_t> uniq;
			for (int64_t i = 0; i <= std::max<int64_t>(lim, 0) / step; i++) {
				uniq.insert(std::min(largest + size_t(i * step), last));
			}
			const std::vector<size_t> steps(uniq.rbegin(), uniq.rend());
			const auto d = NaiveMdeDeltas(h, path, steps, v);
			const size_t b = size_t(std::min_element(d.begin(), d.end()) - d.begin());
			return std::make_pair(steps[b], steps[std::min(b + 1, steps.size() - 1)]);
		};
		const int64_t k = 10;
		auto r = round(0, 1, k);
		int64_t diff = leaves(r.second) - leaves(r.first);
		while (2 * diff > k) {
			r = round(r.second, leaves(r.second) - 2 * diff, k);
			diff = leaves(r.second) - leaves(r.first);
		}
		if (diff > 1) {
			r = round(r.second, leaves(r.second) - 2 * diff, 2 * diff + 1);
		}
		const auto choice = rp::SelectMde(h, path, v, int(k));
		choice_same = choice_same && choice.step == r.first;
		chosen_between += choice.step > 0 && choice.step < last;
	}
	CHECK(deltas_same);
	CHECK(choice_same);
	{
		// review 3441: leaves 47 or more levels below the shallowest are real atoms, not rounding remainders. A
		// cluster at depth about 56 and an outlier in a shallow leaf (1-D, D = 60): every candidate's density must
		// integrate over the atoms to its integral over its own leaves (the share of the points in the box)
		double lo1[1] = {0}, hi1[1] = {1};
		Paving deep = Paving::Make(lo1, hi1, 1, 60);
		rp::CellCounts tc, vc;
		double y, w1[2];
		Label l1;
		for (int i = 0; i < 64; i++) {
			y = std::ldexp(double(i), -56);
			rp::CellOf(deep, &y, w1, &l1);
			tc.Add(l1);
			vc.Add(l1);
		}
		y = 0.9;
		rp::CellOf(deep, &y, w1, &l1);
		tc.Add(l1);
		rp::Validation dv;
		dv.cells = vc.Sorted();
		dv.n = 64;
		auto dh = rp::MakeHistogram(deep, P(Priority::SEB, 1), tc.Sorted(), 0);
		const auto dpath = rp::CoarseningPath(dh, 1.0);
		const std::vector<size_t> dsteps {dpath.size() - 1, dpath.size() / 2, 0};
		bool mass_kept = true;
		for (double m : rp::MdeAtomIntegrals(dh, dpath, dsteps, dv)) {
			mass_kept = mass_kept && std::fabs(m - 1.0) < 1e-9;
		}
		CHECK(mass_kept);
	}
	CHECK(chosen_between > 0); // the mixtures pick a state strictly inside the path
	// input checks (CHANGES-2026 fix 2), and no validation points
	double lo[1] = {0}, hi[1] = {1};
	auto h = Four(P(Priority::SEB, 1));
	const auto path = rp::CoarseningPath(h, 1.0);
	rp::Validation none, some;
	some.n = 3;
	bool threw_k = false, threw_leaves = false, threw_none = false;
	try {
		rp::SelectMde(h, path, some, 3);
	} catch (const rp::Error &) {
		threw_k = true;
	}
	try {
		rp::SelectMde(h, path, some, 10);
	} catch (const rp::Error &) {
		threw_leaves = true;
	}
	try {
		rp::SelectMde(h, path, none, 4);
	} catch (const rp::Error &) {
		threw_none = true;
	}
	CHECK(threw_k && threw_leaves && threw_none);
	(void)lo;
	(void)hi;
}

//! "label:count label:count ..." after a line's first word.
std::vector<rp::Leaf> ParseLeaves(const std::string &line) {
	std::vector<rp::Leaf> out;
	std::istringstream in(line.substr(line.find(' ') + 1));
	std::string tok;
	while (in >> tok) {
		const auto colon = tok.find(':');
		out.push_back(rp::Leaf {Label {0, std::stoull(tok.substr(0, colon))}, std::stoull(tok.substr(colon + 1))});
	}
	return out;
}

void TestMdeExactVectors() {
	// SparkDensityTree v0.2.0's Selection.search (LeastCount, P, no floor, xi 0.1, eps0 0.001, Dbar = dbarFor) on 200
	// random 1-D cases, written by the Scala (test/core/data/mde_exact_vectors.txt): the same states scored (U), the
	// same state chosen, the same leaves, and Dbar computed here to the same double
	std::ifstream file("test/core/data/mde_exact_vectors.txt");
	CHECK(file.good());
	std::string header, stored, kappa, chosen;
	int cases = 0, same_u = 0, same_theta = 0, same_leaves = 0, same_dbar = 0;
	while (std::getline(file, header)) {
		if (header.rfind("case ", 0) != 0) {
			continue;
		}
		std::getline(file, stored);
		std::getline(file, kappa);
		std::getline(file, chosen);
		std::istringstream in(header);
		std::string word, u_list;
		int d = 0, k = 0;
		uint64_t n_prime = 0, phin = 0, steps = 0, theta = 0, rounds = 0;
		int64_t dbar_bits = 0;
		while (in >> word) {
			if (word == "d")
				in >> d;
			else if (word == "nprime")
				in >> n_prime;
			else if (word == "phin")
				in >> phin;
			else if (word == "k")
				in >> k;
			else if (word == "dbar")
				in >> dbar_bits;
			else if (word == "steps")
				in >> steps;
			else if (word == "theta")
				in >> theta;
			else if (word == "rounds")
				in >> rounds;
			else if (word == "u")
				in >> u_list;
		}
		double lo[1] = {0}, hi[1] = {1};
		rp::Histogram h;
		h.paving = Paving::Make(lo, hi, 1, d);
		h.leaves = ParseLeaves(stored);
		h.n = n_prime;
		rp::Validation v;
		for (const auto &kv : ParseLeaves(kappa)) {
			v.cells.push_back(rp::Cell {kv.label, kv.count});
		}
		v.n = phin;
		double dbar;
		std::memcpy(&dbar, &dbar_bits, sizeof dbar);
		rp::MdeExactParams params;
		params.k = k;
		params.dbar = dbar;
		const auto got = rp::SelectMdeExact(h, v, params);
		std::vector<size_t> want_u;
		std::istringstream us(u_list);
		for (std::string t; std::getline(us, t, ',');) {
			want_u.push_back(std::stoull(t));
		}
		std::string got_leaves, want_leaves;
		auto sorted = got.leaves; // the vectors list leaves by label (heap code); rp gives them left to right
		std::sort(sorted.begin(), sorted.end(), [](const rp::Leaf &a, const rp::Leaf &b) { return a.label < b.label; });
		for (const auto &l : sorted) {
			got_leaves += std::to_string(l.label.lo) + ":" + std::to_string(l.count) + " ";
		}
		for (const auto &l : ParseLeaves(chosen)) {
			want_leaves += std::to_string(l.label.lo) + ":" + std::to_string(l.count) + " ";
		}
		cases++;
		same_u += got.scored == want_u;
		same_theta += got.step == theta;
		same_leaves += got_leaves == want_leaves;
		same_dbar += rp::MdeDbar(steps + 1, phin, 20) == dbar;
	}
	CHECK(cases == 200);
	CHECK(same_u == cases);
	CHECK(same_theta == cases);
	CHECK(same_leaves == cases);
	CHECK(same_dbar == cases);
	if (same_u != cases || same_theta != cases || same_leaves != cases || same_dbar != cases) {
		std::printf("mde_exact vectors: %d cases, U %d, theta %d, leaves %d, Dbar %d\n", cases, same_u, same_theta,
		            same_leaves, same_dbar);
	}
}

void TestAxisRuleVectors() {
	// SparkDensityTree v0.2.0's AxisRule.fitLocal on 60 random point sets in [0, 1)^d (test/core/data/
	// axis_rule_vectors.txt, tools/vectors/RpAxisRuleGen.scala): each point placed at its cell centre, the keys at
	// AxisKeyBits, the fit must give the same entries (every split node and its axis) and the same leaf counts
	std::ifstream file("test/core/data/axis_rule_vectors.txt");
	CHECK(file.good());
	std::string header, indices, entries, leaves;
	int cases = 0, same_entries = 0, same_leaves = 0, moved = 0, located = 0;
	while (std::getline(file, header)) {
		if (header.rfind("case ", 0) != 0) {
			continue;
		}
		std::getline(file, indices);
		std::getline(file, entries);
		std::getline(file, leaves);
		std::istringstream in(header);
		std::string word;
		int d = 0, depth = 0, g = 1;
		uint64_t cap = 0, z2 = 0;
		while (in >> word) {
			if (word == "d")
				in >> d;
			else if (word == "depth")
				in >> depth;
			else if (word == "cap")
				in >> cap;
			else if (word == "g")
				in >> g;
			else if (word == "z2")
				in >> z2;
		}
		std::vector<double> lo(size_t(d), 0.0), hi(size_t(d), 1.0);
		const Paving pav = Paving::Make(lo.data(), hi.data(), d, depth);
		const auto bits = rp::AxisKeyBits(pav, g);
		std::map<Label, uint64_t> counts;
		std::vector<std::vector<double>> xs;
		std::istringstream pts(indices.substr(indices.find(' ') + 1));
		for (std::string point; pts >> point;) {
			std::vector<double> x;
			std::istringstream coords(point);
			for (std::string c; std::getline(coords, c, ',');) {
				x.push_back((double(std::stoull(c)) + 0.5) / std::ldexp(1.0, depth));
			}
			Label key;
			CHECK(rp::AxisKey(pav, bits, x.data(), &key));
			counts[key]++;
			xs.push_back(x);
		}
		std::vector<rp::Cell> keys;
		for (const auto &kv : counts) {
			keys.push_back(rp::Cell {kv.first, kv.second});
		}
		rp::AxisRuleParams params;
		params.guard = g;
		params.noise = z2;
		const auto fit = rp::FitAxisRule(pav, bits, keys, double(cap), params);
		auto entries_got = fit.entries;
		std::sort(entries_got.begin(), entries_got.end());
		std::string got, want;
		for (const auto &e : entries_got) {
			got += std::to_string(e.first.lo) + ":" + std::to_string(e.second) + " ";
		}
		std::istringstream es(entries.substr(entries.find(' ') + 1));
		for (std::string tok; es >> tok;) {
			want += tok + " ";
		}
		auto leaves_got = fit.leaves;
		std::sort(leaves_got.begin(), leaves_got.end(),
		          [](const rp::Leaf &a, const rp::Leaf &b) { return a.label < b.label; });
		std::string got_l, want_l;
		for (const auto &l : leaves_got) {
			got_l += std::to_string(l.label.lo) + ":" + std::to_string(l.count) + " ";
		}
		std::istringstream ls(leaves.substr(leaves.find(' ') + 1));
		for (std::string tok; ls >> tok;) {
			want_l += tok + " ";
		}
		// the histogram of the fit: valid as a tree, and every point located through the rule (CellOfRule, as
		// rp_density) lands in the leaf the fit counted it in
		rp::Histogram h;
		h.paving = pav;
		h.leaves = fit.leaves;
		h.rule = fit.rule;
		h.n = xs.size();
		h.params.threshold = double(cap);
		h.DropCells();
		rp::ValidateTree(h);
		const rp::LeafIndex index(h);
		std::vector<uint64_t> tally(h.leaves.size(), 0);
		std::vector<double> work(2 * size_t(d));
		std::unordered_map<Label, int, rp::LabelHash> no_rule;
		for (const auto &x : xs) {
			Label cell, plain, widest;
			CHECK(index.Locate(x.data(), work.data(), &cell));
			const int64_t i = index.Find(cell);
			CHECK(i >= 0);
			tally[size_t(std::max<int64_t>(i, 0))]++;
			CHECK(rp::CellOfRule(pav, no_rule, x.data(), work.data(), &plain));
			CHECK(rp::CellOf(pav, x.data(), work.data(), &widest));
			CHECK(plain == widest); // an empty rule is rho_0's paving
		}
		bool all = true;
		for (size_t i = 0; i < h.leaves.size(); i++) {
			all = all && tally[i] == h.leaves[i].count;
		}
		located += all;
		cases++;
		same_entries += got == want;
		same_leaves += got_l == want_l;
		moved += int(fit.rule.size());
	}
	CHECK(cases == 60);
	CHECK(same_entries == cases);
	CHECK(same_leaves == cases);
	CHECK(moved > 1000); // the data moved many cuts off rho_0 (1,955 of 5,459 entries)
	CHECK(located == cases);
	if (same_entries != cases || same_leaves != cases) {
		std::printf("axis rule vectors: %d cases, entries %d, leaves %d, moved %d\n", cases, same_entries, same_leaves,
		            moved);
	}
}

void TestCoarsenAgainstNaive() {
	// random histograms at D = 40 (every label fits 64 bits: the coarsener's flat table) and D = 100, where a pair of
	// points that part only at depth about 80 forces leaves below depth 63 (its fallback map); SEB and SPC. SPC
	// splits only while (1 - c/n) 2^-depth > threshold, so at D = 100 its threshold is 1e-25 (< 2^-64), to reach that
	// depth too
	std::mt19937_64 rng(29);
	std::uniform_real_distribution<double> unit(0.0, 1.0);
	int cases = 0, deep_cases = 0;
	bool same = true;
	for (int D : {40, 100}) {
		for (int d : {1, 2}) {
			for (Priority priority : {Priority::SEB, Priority::SPC}) {
				for (int rep = 0; rep < 4; rep++) {
					std::vector<double> lo(size_t(d), 0.0), hi(size_t(d), 1.0);
					Paving pav = Paving::Make(lo.data(), hi.data(), d, D);
					rp::CellCounts counts;
					std::vector<double> work(static_cast<size_t>(2 * d)), x(static_cast<size_t>(d));
					for (int i = 0; i < 25 + rep * 10; i++) {
						for (auto &v : x) {
							v = unit(rng);
						}
						if (D == 100 && i < 2) {      // two points that part only at depth about 80: in 2-D the axes
							x.assign(size_t(d), 0.3); // alternate, so x0 at 2^-40 and 2^-39 parts at depth 79
							x[0] = std::ldexp(1.0, (d == 1 ? -80 : -40) + i);
						}
						Label l;
						if (rp::CellOf(pav, x.data(), work.data(), &l)) {
							counts.Add(l);
						}
					}
					const double threshold = priority == Priority::SEB ? 1.0 : D == 100 ? 1e-25 : 1e-12;
					auto h = rp::MakeHistogram(pav, P(priority, threshold), counts.Sorted(), 0);
					bool deep = false;
					for (const auto &leaf : h.leaves) {
						deep = deep || leaf.label.hi != 0;
					}
					deep_cases += deep;
					same = same && deep == (D == 100); // every D = 100 case, SEB and SPC, reaches the fallback map
					std::vector<double> cv_scale;
					std::vector<std::map<Label, uint64_t>> snaps;
					const auto ours = rp::CoarseningPath(h, 1.0), naive = NaivePath(h, cv_scale, snaps);
					same = same && ours.size() == naive.size();
					double carried = 0; // the largest LOO-CV terms carried along the path so far
					for (size_t i = 0; same && i < ours.size(); i++) {
						carried = std::max(carried, cv_scale[i]);
						const double scale = 1 + std::fabs(naive[i].loglik);
						same = ours[i].merged == naive[i].merged && ours[i].n_leaves == naive[i].n_leaves &&
						       std::fabs(ours[i].loglik - naive[i].loglik) < 1e-9 * scale &&
						       std::fabs(ours[i].loocv - naive[i].loocv) < 1e-12 * (1 + carried);
					}
					// the leaves CoarsenTo hands back (rp_select's), deep ones included, against the brute force's
					for (size_t s = 0; same && s < snaps.size(); s++) {
						std::map<Label, uint64_t> got;
						for (const auto &leaf : rp::CoarsenTo(h, ours, s * kSnapEvery).leaves) {
							got[leaf.label] = leaf.count;
						}
						same = got == snaps[s];
					}
					cases++;
				}
			}
		}
	}
	CHECK(same);
	CHECK(cases == 32 && deep_cases == 16); // all sixteen D = 100 cases reached labels deeper than 63
}

void TestSortedOrder() {
	// Sorted() is in label order for labels at depths 20, 60 and 63 (radix sort) and beyond 63 (std::sort)
	std::mt19937_64 rng(19);
	for (int depth : {20, 60, 63, 64, 100}) {
		rp::CellCounts c; // never dense
		std::vector<Label> labels;
		for (int i = 0; i < 30000; i++) {
			Label l = Label::Root();
			for (int j = 0; j < depth; j++) {
				l = l.Child(unsigned(rng() & 1u));
			}
			labels.push_back(l);
			c.Add(l);
		}
		std::sort(labels.begin(), labels.end());
		labels.erase(std::unique(labels.begin(), labels.end()), labels.end());
		const auto cells = c.Sorted();
		CHECK(cells.size() == labels.size());
		bool ordered = true;
		for (size_t i = 0; i < cells.size(); i++) {
			ordered = ordered && cells[i].label == labels[i];
		}
		CHECK(ordered);
	}
}

void TestAbsorbParallel() {
	// states of depth 40 (never dense) with overlapping labels: absorbed into one and merged on 1, 4 and 18 threads,
	// the cells equal those of one state that saw every label
	const int depth = 40;
	std::mt19937_64 rng(23);
	rp::CellCounts all(depth);
	std::vector<rp::CellCounts> states;
	for (int t = 0; t < 7; t++) {
		states.emplace_back(depth);
		for (int i = 0; i < 20000; i++) {
			const Label l {0, (uint64_t(1) << depth) + (rng() >> 20) % 30000};
			states.back().Add(l);
			all.Add(l);
		}
		states.back().skipped = uint64_t(t);
	}
	const auto want = all.Sorted();
	for (unsigned threads : {1u, 4u, 18u}) {
		std::vector<rp::CellCounts> copy = states;
		rp::CellCounts target = std::move(copy[0]);
		for (size_t t = 1; t < copy.size(); t++) {
			target.Absorb(std::move(copy[t]));
		}
		CHECK(target.HasParts() && target.skipped == 21);
		const auto got = target.Sorted(threads);
		CHECK(got.size() == want.size());
		CHECK(std::equal(got.begin(), got.end(), want.begin(), want.end(),
		                 [](const Cell &a, const Cell &b) { return a.label == b.label && a.count == b.count; }));
	}
	// a depth that can be dense, or labels deeper than 63, fall back to Merge: no kept tables
	rp::CellCounts d20(20), other20(20);
	d20.Add(Label {0, uint64_t(1) << 20});
	other20.Add(Label {0, (uint64_t(1) << 20) + 1});
	d20.Absorb(std::move(other20));
	CHECK(!d20.HasParts() && d20.Sorted(4).size() == 2);
	// counts that wrap when summed in a worker thread throw on the caller's thread
	rp::CellCounts big(depth, UINT64_MAX);
	big.Add(Label {0, uint64_t(1) << depth});
	for (int i = 0; i < 63; i++) {
		rp::CellCounts c = big;
		big.Merge(c); // 2^63
	}
	rp::CellCounts twin = big;
	big.Absorb(std::move(twin));
	CHECK(big.HasParts());
	CHECK_THROWS(big.Sorted(4));
}

} // namespace

void RunHistTests() {
	TestShouldSplit();
	TestBuild();
	TestDensity();
	TestCoarsenHand();
	TestCoarsenRandom();
	TestMergeHistograms();
	TestHugeVolume();
	TestMergeOrder();
	TestFormat();
	TestCorruption();
	TestValidateTree();
	TestDenseCounts();
	TestCellCountsBytes();
	TestCountOverflow();
	TestFlatMap();
	TestFlatMapErase();
	TestCoarsenAgainstNaive();
	TestAxisRuleVectors();
	TestSelectShortcuts();
	TestMde();
	TestMdeExactVectors();
	TestSortedOrder();
	TestAbsorbParallel();
}
