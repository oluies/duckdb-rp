// rp core: regular paving labels and geometry. No DuckDB headers (NOTES.md, Section 10).
//
// A cell is a node of the infinite plane binary tree: root = 1, left(n) = 2n, right(n) = 2n + 1, depth =
// index of the most significant bit (NOTES.md, Section 1). Labels are 128-bit (depth <= 127), held in a
// portable struct because MSVC has no unsigned __int128. TODO: BIT/BLOB labels for depth > 127.
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rp {

//! Largest supported depth: a depth-D label needs D + 1 bits.
constexpr int kMaxDepth = 127;

//! Invalid arguments (dimension mismatch, bad box, depth out of range, ...). Bindings turn it into a SQL error.
class Error : public std::runtime_error {
public:
	explicit Error(const std::string &msg) : std::runtime_error(msg) {
	}
};

//! A node label, value = hi * 2^64 + lo.
struct Label {
	uint64_t hi = 0;
	uint64_t lo = 1;

	static Label Root() {
		return Label {0, 1};
	}
	//! The child: 2n + bit.
	Label Child(unsigned bit) const {
		return Label {(hi << 1u) | (lo >> 63u), (lo << 1u) | (bit & 1u)};
	}
	//! The ancestor k levels up (n >> k), 0 <= k <= 127.
	Label Ancestor(int k) const;
	//! n << k (0 <= k <= 127); the leftmost descendant k levels down.
	Label Shl(int k) const;
	//! Index of the most significant bit; labels are >= 1.
	int Depth() const;
	bool operator==(const Label &o) const {
		return hi == o.hi && lo == o.lo;
	}
	bool operator!=(const Label &o) const {
		return !(*this == o);
	}
	bool operator<(const Label &o) const {
		return hi != o.hi ? hi < o.hi : lo < o.lo;
	}
	//! Label 0 is no node: the parent of the root, and an invalid label in input.
	bool IsZero() const {
		return hi == 0 && lo == 0;
	}
	bool IsRight() const {
		return (lo & 1u) != 0;
	}
};

// The hash multiplies and wraps on purpose; clang's unsigned-integer-overflow check (make test_core) is told so.
#if defined(__clang__)
#define RP_WRAPS_ON_PURPOSE __attribute__((no_sanitize("unsigned-integer-overflow")))
#else
#define RP_WRAPS_ON_PURPOSE
#endif

struct LabelHash {
	RP_WRAPS_ON_PURPOSE size_t operator()(const Label &l) const {
		uint64_t h = l.lo * 0x9E3779B97F4A7C15ULL ^ (l.hi + 0x632BE59BD9B4E019ULL + (l.lo >> 29u));
		return static_cast<size_t>(h ^ (h >> 31u));
	}
};

//! The root box, the maximal depth and the split axis per depth (NOTES.md, Section 2).
struct Paving {
	int d = 0;
	int depth = 0;
	std::vector<double> lo, hi;
	//! axis split at each depth 0 .. depth-1: the first widest coordinate of the boxes at that depth.
	std::vector<int> order;
	double root_volume = 0;

	//! Validates and builds; throws Error. With `need_volume` (histograms) the root volume and the depth-D cell volume
	//! must also be normal doubles; labels alone (rp_cell) need neither.
	static Paving Make(const double *lo, const double *hi, int d, int depth, bool need_volume = true);
	//! Volume of any cell at depth k: root_volume * 2^-k.
	double VolumeAt(int k) const;
	bool SameGeometry(const Paving &o) const;
	//! The same dimension and root box, D aside: then a label names the same cell in both (the split order of one
	//! is a prefix of the other's).
	bool SameBox(const Paving &o) const;
};

//! Axis split at each of the first `depth` levels: the first (lowest index) widest coordinate, the split
//! width halved each time (SparksInTheDark WidestSplitTree.splitOrderToDepth).
std::vector<int> SplitOrder(const double *lo, const double *hi, int d, int depth);

//! The depth-`p.depth` cell holding x, in O(depth). x >= mid goes right, x < mid left, mid = (lo + hi) / 2
//! on the current box (NOTES.md, Decisions 1). Returns false if x is outside the closed root box or NaN.
//! `work` must hold 2 * d doubles.
bool CellOf(const Paving &p, const double *x, double *work, Label *out);

//! Decimal digits of a label (for tests and messages).
std::string ToString(const Label &l);

} // namespace rp
