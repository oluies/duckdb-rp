// Standalone tests of src/core (no DuckDB), run under ASan/UBSan by `make test_core`.
// Expected values are derived by hand; the arithmetic is in the comments.
#include "check.hpp"
#include "rp_core.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

int g_failures = 0;
int g_checks = 0;

void RunHistTests();
void RunDistanceTests();

using rp::Label;
using rp::Paving;

static std::string CellStr(const Paving &p, std::vector<double> x) {
	std::vector<double> work(2 * p.d);
	Label lab;
	if (!rp::CellOf(p, x.data(), work.data(), &lab)) {
		return "NULL";
	}
	return rp::ToString(lab);
}

static void TestLabelOps() {
	Label r = Label::Root();
	CHECK(r.Depth() == 0);
	CHECK(r.Child(0).lo == 2 && r.Child(1).lo == 3);
	// 2^64: 63 left steps after the first, then depth 64
	Label l = r;
	for (int i = 0; i < 64; i++) {
		l = l.Child(0);
	}
	CHECK(l.hi == 1 && l.lo == 0 && l.Depth() == 64);
	CHECK(l.Ancestor(64) == r);
	CHECK(l.Ancestor(1).lo == (uint64_t(1) << 63) && l.Ancestor(1).hi == 0);
	// all ones at depth 127 = 2^128 - 1
	Label ones = r;
	for (int i = 0; i < 127; i++) {
		ones = ones.Child(1);
	}
	CHECK(ones.Depth() == 127);
	CHECK(rp::ToString(ones) == "340282366920938463463374607431768211455");
	CHECK(ones.Ancestor(127) == r);
	CHECK(ones.Ancestor(126).lo == 3);
	CHECK(rp::ToString(Label {0, 13}) == "13");
	CHECK((Label {0, 5} < Label {1, 0}));
}

static void TestSplitOrder() {
	// widths (2, 1): axis 0 (-> 1, 1), tie -> axis 0 (-> 0.5, 1), axis 1 (-> 0.5, 0.5), tie -> axis 0
	double lo[2] = {0, 0}, hi[2] = {2, 1};
	auto o = rp::SplitOrder(lo, hi, 2, 4);
	CHECK((o == std::vector<int> {0, 0, 1, 0}));
	// cube in 3D cycles 0, 1, 2, 0, ...
	double clo[3] = {0, 0, 0}, chi[3] = {1, 1, 1};
	CHECK((rp::SplitOrder(clo, chi, 3, 5) == std::vector<int> {0, 1, 2, 0, 1}));
}

static void TestCells1D() {
	double lo = 0, hi = 1;
	Paving p1 = Paving::Make(&lo, &hi, 1, 1);
	CHECK(CellStr(p1, {0.25}) == "2"); // 0.25 < 0.5: left -> 0b10
	CHECK(CellStr(p1, {0.5}) == "3");  // midpoint goes right -> 0b11
	CHECK(CellStr(p1, {0.0}) == "2");  // lo is inside
	CHECK(CellStr(p1, {1.0}) == "3");  // hi is inside (closed root box)
	CHECK(CellStr(p1, {1.5}) == "NULL");
	CHECK(CellStr(p1, {-0.1}) == "NULL");
	CHECK(CellStr(p1, {NAN}) == "NULL");
	Paving p2 = Paving::Make(&lo, &hi, 1, 2);
	CHECK(CellStr(p2, {0.5}) == "6");  // right [0.5,1], then 0.5 < 0.75 left -> 0b110
	CHECK(CellStr(p2, {0.75}) == "7"); // right, then 0.75 >= 0.75 right -> 0b111
	CHECK(CellStr(p2, {0.25}) == "5"); // left [0,0.5], then 0.25 >= 0.25 right -> 0b101
	CHECK(CellStr(p2, {1.0}) == "7");
	Paving p0 = Paving::Make(&lo, &hi, 1, 0);
	CHECK(CellStr(p0, {0.3}) == "1");
	Paving p127 = Paving::Make(&lo, &hi, 1, 127);
	CHECK(CellStr(p127, {1.0}) == "340282366920938463463374607431768211455");
	// lo goes left at every level: 2^127
	CHECK(CellStr(p127, {0.0}) == "170141183460469231731687303715884105728");
}

static void TestCells2D() {
	// root [0,2] x [0,1], order 0, 0, 1 (TestSplitOrder)
	double lo[2] = {0, 0}, hi[2] = {2, 1};
	Paving p = Paving::Make(lo, hi, 2, 3);
	// (1, 0.5): x0 >= 1 R, x0 [1,2]; 1 < 1.5 L, x0 [1,1.5]; x1 0.5 >= 0.5 R -> 0b1101
	CHECK(CellStr(p, {1, 0.5}) == "13");
	// (0.3, 0.9): L [0,1]; 0.3 < 0.5 L; 0.9 >= 0.5 R -> 0b1001
	CHECK(CellStr(p, {0.3, 0.9}) == "9");
	CHECK(CellStr(p, {2, 1}) == "15"); // corner hi: R R R
	CHECK(CellStr(p, {0, 0}) == "8");  // corner lo: L L L
	CHECK(CellStr(p, {2.1, 0}) == "NULL");
	CHECK(p.root_volume == 2.0);
	CHECK(p.VolumeAt(3) == 0.25);
}

static void TestValidation() {
	double lo[2] = {0, 0}, hi[2] = {1, 1}, bad[2] = {1, 0};
	CHECK_THROWS(Paving::Make(lo, hi, 2, 128));
	CHECK_THROWS(Paving::Make(lo, hi, 2, -1));
	CHECK_THROWS(Paving::Make(lo, bad, 2, 3)); // hi[1] == lo[1]
	CHECK_THROWS(Paving::Make(lo, hi, 0, 3));
	double inf_hi[1] = {INFINITY};
	CHECK_THROWS(Paving::Make(lo, inf_hi, 1, 3));
	double big_lo[1] = {-1.7e308}, big_hi[1] = {1.7e308}; // width overflows
	CHECK_THROWS(Paving::Make(big_lo, big_hi, 1, 3));
	double hl[1] = {1e308}, hh[1] = {1.5e308}; // root lo + hi overflows
	CHECK_THROWS(Paving::Make(hl, hh, 1, 3));
	// root volume 1e200 * 1e200 * 1e-200 = 1e200 fits although the running product 1e400 would not
	double vl[3] = {0, 0, 0}, vh[3] = {1e200, 1e200, 1e-200};
	Paving pv = Paving::Make(vl, vh, 3, 0);
	CHECK(std::fabs(pv.root_volume / 1e200 - 1) < 1e-12);
	double ol[2] = {0, 0}, oh[2] = {1e200, 1e200}; // 1e400 is not a DOUBLE
	CHECK_THROWS(Paving::Make(ol, oh, 2, 0));
	double ul[1] = {0}, uh[1] = {1e-300}; // 1e-300 * 2^-127 is subnormal
	CHECK(Paving::Make(ul, uh, 1, 10).root_volume == 1e-300);
	CHECK_THROWS(Paving::Make(ul, uh, 1, 127));
	CHECK(Paving::Make(ul, uh, 1, 127, false).depth == 127); // labels alone need no volume
	CHECK(Paving::Make(ol, oh, 2, 0, false).d == 2);
	double zl[1] = {0}, zh[1] = {1.5e308}; // root sum finite, but the box [0.75e308, 1.5e308] would overflow
	CHECK_THROWS(Paving::Make(zl, zh, 1, 3));
}

//! One axis of RootBoxOfHull: the box's bounds and unit depth.
static bool Box1(double m, double big_m, rp::RootKind kind, double lo, double hi, int unit_depth) {
	const rp::RootBox b = rp::RootBoxOfHull(&m, &big_m, 1, kind);
	return b.lo[0] == lo && b.hi[0] == hi && b.unit_depth == unit_depth;
}

static void TestRootBox() {
	using rp::RootKind;
	CHECK(Box1(0, 1, RootKind::R, 0, 2, 1));                        // 2^1 > 1: side 2
	CHECK(Box1(0.25, 0.75, RootKind::R, 0, 1, 0));                  // 2^0 > 0.5, corner floor(0.25) = 0
	CHECK(Box1(0.75, 1.25, RootKind::R, 0, 2, 1));                  // max >= corner + 1: the side doubled
	CHECK(Box1(-3, -1, RootKind::R, -4, 0, 2));                     // 2^2 > 2, corner 4 floor(-3/4) = -4
	CHECK(Box1(3, 3, RootKind::R, 3, 3 + std::ldexp(1.0, -51), 0)); // a constant axis: side ulp(3)
	CHECK(Box1(0, 0, RootKind::R, 0, std::ldexp(1.0, -1074), 0));
	// max - min = 1 - 2^-60 rounds to 1 in doubles; the exact width is below 1, so K = 0 and the box is [-1, 0).
	// fl(max - min) alone gives K = 1 and the box [-2, 0).
	CHECK(Box1(-1, -std::ldexp(1.0, -60), RootKind::R, -1, 0, 0));
	CHECK(Box1(0, 0, RootKind::Centred, 0, 1, 0));       // the cube [-1, 1), its right half
	CHECK(Box1(0.5, 3.5, RootKind::Centred, 0, 4, 2));   // units 0 and 3 in [-4, 4): right, then they part
	CHECK(Box1(-0.5, 0.5, RootKind::Centred, -1, 1, 1)); // units -1 and 0 part at once: the whole cube
	double mins[2] = {0, -1}, maxs[2] = {1, 3};
	// axis 1: width 4, K = 3, corner 8 floor(-1/8) = -8, and 3 >= -8 + 8 doubles the side: [-8, 8)
	const rp::RootBox b = rp::RootBoxOfHull(mins, maxs, 2, RootKind::R);
	CHECK(b.lo[0] == 0 && b.hi[0] == 2 && b.lo[1] == -8 && b.hi[1] == 8 && b.unit_depth == 5);
	CHECK_THROWS(rp::RootBoxOfHull(mins, maxs, 0, RootKind::R));
	double nan[1] = {NAN}, one[1] = {1}, zero[1] = {0}, wide_lo[1] = {-1.7e308}, wide_hi[1] = {1.7e308};
	CHECK_THROWS(rp::RootBoxOfHull(nan, one, 1, RootKind::R));
	CHECK_THROWS(rp::RootBoxOfHull(one, zero, 1, RootKind::R)); // min > max
	CHECK_THROWS(rp::RootBoxOfHull(wide_lo, wide_hi, 1, RootKind::R));
	CHECK_THROWS(rp::RootBoxOfHull(wide_lo, wide_hi, 1, RootKind::Centred));
}

int main() {
	TestLabelOps();
	TestSplitOrder();
	TestCells1D();
	TestCells2D();
	TestValidation();
	TestRootBox();
	RunHistTests();
	RunDistanceTests();
	std::printf("test_core: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
