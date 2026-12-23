// Core tests of the L1 distance (rp_distance.hpp; NOTES.md, Section 16), against a brute force over every depth-M
// cell, written apart from the merge of runs it checks.
#include "check.hpp"
#include "rp_distance.hpp"
#include "rp_hist.hpp"

#include <cmath>
#include <random>
#include <string>
#include <vector>

using rp::L1At;
using rp::Label;
using rp::Leaf;
using rp::Params;
using rp::Paving;

namespace {

rp::Histogram Hist(const std::vector<double> &xs, int depth, double threshold, double lo = 0, double hi = 1) {
	Paving p = Paving::Make(&lo, &hi, 1, depth);
	rp::CellCounts counts;
	std::vector<double> work(2);
	for (double x : xs) {
		Label l;
		CHECK(rp::CellOf(p, &x, work.data(), &l));
		counts.Add(l);
	}
	Params params;
	params.threshold = threshold;
	return rp::MakeHistogram(p, params, counts.Sorted(), 0);
}

//! The leaf of h holding depth-m cell `cell` (0-based, left to right), or nullptr: a scan over the leaves.
const Leaf *LeafHolding(const rp::Histogram &h, uint64_t cell, int m) {
	for (const auto &leaf : h.leaves) {
		const int k = leaf.Depth();
		const uint64_t label = leaf.label.lo; // depth <= 63 in the brute force
		if ((cell >> (m - k)) + (uint64_t(1) << k) == label) {
			return &leaf;
		}
	}
	return nullptr;
}

double CellMass(const rp::Histogram &h, const Leaf *leaf, int m) {
	return leaf ? double(leaf->count) / double(h.n) * std::ldexp(1.0, -(m - leaf->Depth())) : 0.0;
}

//! The finer distance by brute force: |P_a - P_b| on every depth-m cell.
double BruteFiner(const rp::Histogram &a, const rp::Histogram &b) {
	const int m = std::max(a.paving.depth, b.paving.depth);
	double total = 0;
	for (uint64_t cell = 0; cell < (uint64_t(1) << m); cell++) {
		total += std::fabs(CellMass(a, LeafHolding(a, cell, m), m) - CellMass(b, LeafHolding(b, cell, m), m));
	}
	return total;
}

bool Inside(const Label &inner, const Label &outer) { // inner at or below outer (depth <= 63)
	const int d = inner.Depth() - outer.Depth();
	return d >= 0 && (inner.lo >> d) == outer.lo;
}

//! The coarser distance by brute force: the leaves of either histogram in no leaf of the other, each with the
//! probability of every leaf at or below it.
double BruteCoarser(const rp::Histogram &a, const rp::Histogram &b) {
	std::vector<Label> outer;
	auto add_outer = [&](const rp::Histogram &h, const rp::Histogram &other) {
		for (const auto &leaf : h.leaves) {
			bool inside = false;
			for (const auto &o : other.leaves) {
				inside = inside || (Inside(leaf.label, o.label) && !(leaf.label == o.label && &h == &b));
			}
			if (!inside) {
				outer.push_back(leaf.label);
			}
		}
	};
	add_outer(a, b);
	add_outer(b, a);
	double total = 0;
	for (const auto &o : outer) {
		double pa = 0, pb = 0;
		for (const auto &leaf : a.leaves) {
			pa += Inside(leaf.label, o) ? double(leaf.count) / double(a.n) : 0;
		}
		for (const auto &leaf : b.leaves) {
			pb += Inside(leaf.label, o) ? double(leaf.count) / double(b.n) : 0;
		}
		total += std::fabs(pa - pb);
	}
	return total;
}

double SumParts(const std::vector<rp::L1Piece> &parts) {
	double s = 0;
	for (const auto &p : parts) {
		s += p.contribution;
	}
	return s;
}

void TestHand() {
	// a: two points at 0.1, D = 2, threshold 0: leaf 4 = [0, .25), density 4. b: 0.1 and 0.3, D = 1: leaf 2,
	// density 2. Finer: |4 - 2| .25 + |0 - 2| .25 = 1, as cell 4 and the remainder of leaf 2. Coarser: 0.
	auto a = Hist({0.1, 0.1}, 2, 0), b = Hist({0.1, 0.3}, 1, 0);
	CHECK(rp::L1Distance(a, b, L1At::FINER) == 1.0);
	CHECK(rp::L1Distance(b, a, L1At::FINER) == 1.0);
	CHECK(rp::L1Distance(a, b, L1At::COARSER) == 0.0);
	CHECK(rp::L1Distance(a, a, L1At::FINER) == 0.0);
	auto parts = rp::L1Parts(a, b, L1At::FINER);
	CHECK(parts.size() == 2);
	CHECK(rp::ToString(parts[0].label) == "4" && !parts[0].remainder && parts[0].contribution == 0.5);
	CHECK(parts[0].density_a == 4.0 && parts[0].density_b == 2.0 && parts[0].volume == 0.25);
	CHECK(rp::ToString(parts[1].label) == "2" && parts[1].remainder && parts[1].volume == 0.25);
	CHECK(parts[1].density_a == 0.0 && parts[1].density_b == 2.0);
	// a leaf of one histogram alone, whole (not a remainder): 0.1 against 0.9, disjoint, 2
	auto c = Hist({0.1}, 1, 0), e = Hist({0.9}, 3, 0);
	CHECK(rp::L1Distance(c, e, L1At::FINER) == 2.0 && rp::L1Distance(c, e, L1At::COARSER) == 2.0);
	for (const auto &p : rp::L1Parts(c, e, L1At::FINER)) {
		CHECK(!p.remainder);
	}
}

void TestDeep() {
	// D = 100: labels and positions past 64 bits. a: one point at each end of [0, 1]; b: two at 1.
	auto a = Hist({0.0, 1.0}, 100, 0), b = Hist({1.0, 1.0}, 100, 0);
	CHECK(rp::L1Distance(a, b, L1At::FINER) == 1.0);
	CHECK(rp::L1Distance(a, b, L1At::COARSER) == 1.0);
	// all of b's probability in the rightmost cell at depth 100, against the rightmost cell at depth 40
	auto c = Hist({1.0}, 40, 0);
	CHECK(rp::L1Distance(b, c, L1At::COARSER) == 0.0);
	const double finer = rp::L1Distance(b, c, L1At::FINER);
	CHECK(std::fabs(finer - 2 * (1 - std::ldexp(1.0, -60))) < 1e-15);
	auto parts = rp::L1Parts(c, b, L1At::FINER);
	CHECK(parts.size() == 2 && parts[1].remainder); // c's leaf, the rest of it outside b's
	CHECK(std::fabs(SumParts(parts) - finer) < 1e-15);
	// D = 127, the largest: positions up to 2^127
	auto d = Hist({0.0, 1.0}, 127, 0), f = Hist({1.0, 1.0}, 127, 0);
	CHECK(rp::L1Distance(d, f, L1At::FINER) == 1.0);
}

void TestRandom() {
	// random histograms in [0, 1], D up to 10, against the brute force over all depth-M cells
	std::mt19937_64 rng(42);
	std::uniform_real_distribution<double> unit(0, 1);
	for (int trial = 0; trial < 300; trial++) {
		auto random_hist = [&]() {
			std::vector<double> xs(1 + rng() % 60);
			const double centre = unit(rng), spread = 0.05 + 0.5 * unit(rng);
			for (auto &x : xs) {
				x = std::min(1.0, std::max(0.0, centre + spread * (unit(rng) - 0.5)));
			}
			return Hist(xs, 1 + int(rng() % 10), double(rng() % 4));
		};
		auto a = random_hist(), b = random_hist();
		for (L1At at : {L1At::FINER, L1At::COARSER}) {
			const double got = rp::L1Distance(a, b, at);
			const double want = at == L1At::FINER ? BruteFiner(a, b) : BruteCoarser(a, b);
			CHECK(std::fabs(got - want) < 1e-12);
			CHECK(std::fabs(got - rp::L1Distance(b, a, at)) < 1e-12);
			CHECK(std::fabs(SumParts(rp::L1Parts(a, b, at)) - got) < 1e-12);
		}
		CHECK(rp::L1Distance(a, b, L1At::COARSER) <= rp::L1Distance(a, b, L1At::FINER) + 1e-12);
	}
}

void TestErrors() {
	auto a = Hist({0.1}, 2, 0), wide = Hist({0.1}, 2, 0, 0, 2);
	CHECK_THROWS(rp::L1Distance(a, wide, L1At::FINER));
	auto empty = a;
	empty.n = 0;
	empty.leaves.clear();
	CHECK_THROWS(rp::L1Distance(a, empty, L1At::COARSER));
	CHECK(rp::ParseL1At("Finer") == L1At::FINER && rp::ParseL1At("COARSER") == L1At::COARSER);
	CHECK_THROWS(rp::ParseL1At("finest"));
}

} // namespace

void RunDistanceTests() {
	TestHand();
	TestDeep();
	TestRandom();
	TestErrors();
}
