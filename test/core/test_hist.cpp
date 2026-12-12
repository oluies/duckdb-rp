// Core tests of the histogram: split rules, the top-down build, merging, the binary format (no DuckDB).
// Expected trees are derived by hand; the arithmetic is in the comments.
#include "check.hpp"
#include "rp_hist.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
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
		try {
			auto h = Deser(b);
			rp::CheckLeaves(h.cells, h.leaves, h.paving.depth);
		} catch (const rp::Error &) {
			rejected++;
		}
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
}

} // namespace

void RunHistTests() {
	TestShouldSplit();
	TestBuild();
	TestMergeOrder();
	TestFormat();
	TestCorruption();
}
