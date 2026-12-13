// F2 (test/ephyra/NOTES.md, found by CodeRabbit, confirmed here): rp::CheckLeaves computes a leaf's descendant
// range before checking its label. A zero label has depth -1, which passes the depth guard, and at D = 127 the
// range needs Shl(128): a 64-bit shift by 64, undefined behaviour. Expected (FORMAT.md, "Validation on read"):
// such leaves are rejected with an error. FIXED; the same check runs in make test_core (test_hist.cpp). Run alone:
//   c++ -std=c++17 -fsanitize=undefined -fno-sanitize-recover=undefined -Isrc/include \
//       test/ephyra/repro/f2_zero_label_ub.cpp src/core/*.cpp -o build/f2 && build/f2
#include "rp_hist.hpp"

#include <cstdio>

int main() {
	rp::Label deep = rp::Label::Root();
	for (int i = 0; i < 127; i++) {
		deep = deep.Child(0);
	}
	const std::vector<rp::Cell> cells {rp::Cell {deep, 1}};
	const std::vector<rp::Leaf> leaves {rp::Leaf {deep, 1}, rp::Leaf {rp::Label {0, 0}, 1}};
	try {
		rp::CheckLeaves(cells, leaves, 127);
		std::puts("accepted (wrong)");
		return 1;
	} catch (const rp::Error &e) {
		std::printf("rejected: %s\n", e.what());
		return 0;
	}
}
