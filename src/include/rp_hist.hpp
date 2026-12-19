// rp core: the histogram (cells at depth D, the adaptive tree's leaves) and its binary format.
// No DuckDB headers. NOTES.md, Sections 3-4 and Decisions.
#pragma once

#include "rp_core.hpp"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace rp {

enum class Priority : uint8_t { SEB = 0, SPC = 1 };

//! "seb" or "spc" (case-insensitive); throws Error otherwise.
Priority ParsePriority(const std::string &name);
const char *PriorityName(Priority p);
//! The default threshold of a priority: SEB 10 (the reference's countLim), SPC 0.001 (its test lims).
double DefaultThreshold(Priority p);

struct Params {
	Priority priority = Priority::SEB;
	double threshold = 10;
};

//! A cell at depth D with its count (count > 0).
struct Cell {
	Label label;
	uint64_t count;
};

//! A leaf of the adaptive tree.
struct Leaf {
	Label label;
	uint64_t count;
	int Depth() const {
		return label.Depth();
	}
};

//! Whether a non-empty cell at depth `depth` < D is split (NOTES.md, Decisions 2):
//! SEB: count > threshold; SPC: count > n/2 or (1 - count/n) * 2^-depth > threshold.
bool ShouldSplit(const Params &params, uint64_t count, uint64_t n, int depth);

//! The aggregate's state: depth-D label -> count, and the rows that got no cell.
//! Depth-D label -> count. A hash map at first; for depth <= kDenseMaxDepth it switches to a dense array of 2^D
//! counters, indexed by label - 2^D, once it holds dense_from distinct cells (by default 2^D / 8, where the array
//! is no larger than the map: 8 bytes a counter against 50-60 bytes a map entry). The array needs no hashing,
//! its order is label order, and its size is fixed whatever n is. Many small states (GROUP BY) stay maps.
//! Counters are 64-bit; merging uses checked additions, so a wrap throws instead of passing silently.
class CellCounts {
public:
	static constexpr int kDenseMaxDepth = 26; //!< 2^26 counters = 512 MiB

	//! depth < 0 (the default): never dense. dense_from = 0: the default threshold, 2^depth / 8.
	explicit CellCounts(int depth = -1, uint64_t dense_from = 0);

	void Add(const Label &l) {
		if (!dense_.empty()) {
			AddDense(l);
			return;
		}
		uint64_t &c = map_[l];
		distinct_ += c == 0;
		c++;
		if (distinct_ >= dense_from_) {
			ToDense();
		}
	}
	//! Adds every count of `other` (order-independent: the result never depends on thread count).
	void Merge(const CellCounts &other);
	//! The cells sorted by label (= left-to-right order, all labels at one depth).
	std::vector<Cell> Sorted() const;
	//! Distinct cells counted so far.
	uint64_t Distinct() const {
		return distinct_;
	}
	bool IsDense() const {
		return !dense_.empty();
	}

	uint64_t skipped = 0;

private:
	void AddDense(const Label &l) {
		uint64_t &c = dense_[Index(l)];
		distinct_ += c == 0;
		c++; // 64 bits: a wrap needs 2^64 points in one cell
	}
	size_t Index(const Label &l) const;
	//! Calls f(label, count) for every counted cell: in label order when dense, in map order otherwise.
	template <class F>
	void ForEach(F f) const {
		if (dense_.empty()) {
			for (const auto &kv : map_) {
				f(kv.first, kv.second);
			}
			return;
		}
		const uint64_t base = uint64_t(1) << unsigned(depth_);
		for (size_t i = 0; i < dense_.size(); i++) {
			if (dense_[i]) {
				f(Label {0, base + i}, dense_[i]);
			}
		}
	}
	//! Adds c to the count of l (checked).
	void AddCount(const Label &l, uint64_t c);
	void ToDense();

	int depth_;
	uint64_t dense_from_; //!< distinct cells at which the map becomes an array (UINT64_MAX: never)
	uint64_t distinct_ = 0;
	std::unordered_map<Label, uint64_t, LabelHash> map_;
	std::vector<uint64_t> dense_;
};

//! Called now and then during long loops; returns true to stop (the query was interrupted).
using Interrupted = std::function<bool()>;
//! Thrown when Interrupted returned true.
class InterruptedError : public Error {
public:
	InterruptedError() : Error("rp: interrupted") {
	}
};

struct Histogram {
	Paving paving;
	Params params;
	uint64_t n = 0;           //!< points in the root box (= sum of cell counts)
	uint64_t skipped = 0;     //!< rows outside the box, with NaN or with NULL coordinates
	std::vector<Cell> cells;  //!< depth-D cells, sorted
	std::vector<Leaf> leaves; //!< leaves of the adaptive (or selected) tree, left to right

	double Volume(const Leaf &l) const {
		return paving.VolumeAt(l.Depth());
	}
	double Density(const Leaf &l) const {
		return (double(l.count) / double(n)) / Volume(l); // no n * volume: it can overflow
	}
};

//! The threshold tree's leaves from sorted depth-D cells: split a non-empty cell top-down while
//! depth < D and ShouldSplit (NOTES.md, Section 4). Empty children are never created.
std::vector<Leaf> BuildLeaves(const std::vector<Cell> &cells, int max_depth, const Params &params,
                              const Interrupted &interrupted = nullptr);

//! Cells + parameters -> histogram with the threshold tree's leaves.
Histogram MakeHistogram(Paving paving, Params params, std::vector<Cell> cells, uint64_t skipped,
                        const Interrupted &interrupted = nullptr);

//! Checks that `leaves` partition `cells` (left-to-right, no ancestor pairs, each cell under exactly one leaf,
//! leaf count = sum of its cells). Throws Error.
void CheckLeaves(const std::vector<Cell> &cells, const std::vector<Leaf> &leaves, int max_depth);

//! Finds the leaf holding a depth-D cell in O(log leaves): each leaf's label left-aligned to depth D (its leftmost
//! depth-D descendant) is increasing along the leaves, so the candidate is the last leaf starting at or before the
//! cell.
class LeafIndex {
public:
	explicit LeafIndex(const Histogram &h);
	//! The leaf's index, or -1 if the cell lies in no leaf (an empty region).
	int64_t Find(const Label &cell) const;

private:
	const Histogram &h_;
	std::vector<Label> starts_;
};

//! The histogram's density at x (count / (n * volume) of the leaf holding x), 0 if x is in no leaf or outside
//! the root box. `work` holds 2 * d doubles. Returns false if x has a NaN coordinate.
bool DensityAt(const Histogram &h, const LeafIndex &index, const double *x, double *work, double *out);

//! The histogram of the union of two data sets: cells added per label (exact: the depth-D cells are a sufficient
//! statistic), counts and skipped rows summed, the threshold tree rebuilt (a selection on either is dropped).
//! Needs the same root box, D, priority and threshold; throws Error otherwise.
Histogram MergeHistograms(const Histogram &a, const Histogram &b, const Interrupted &interrupted = nullptr);

//! Checks a histogram built from untrusted parts (a blob, a STRUCT): finite threshold, cells distinct, sorted,
//! at depth D, non-empty and summing to n, and leaves partitioning them. Throws Error.
void Validate(const Histogram &h);

//! Checks only the tree of a histogram whose cells were not read (rp_density): finite threshold, leaves valid, left
//! to right without overlap, their counts summing to n. Enough for DensityAt, which reads no cells. Throws Error.
void ValidateTree(const Histogram &h);

//! Versioned little-endian binary format (FORMAT.md). Round-trips exactly.
std::string Serialize(const Histogram &h);
//! Parses and fully validates; throws Error on any malformed input.
Histogram Deserialize(const uint8_t *data, size_t size);

} // namespace rp
