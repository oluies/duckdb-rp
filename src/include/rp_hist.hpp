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
struct CellCounts {
	std::unordered_map<Label, uint64_t, LabelHash> counts;
	uint64_t skipped = 0;

	void Add(const Label &l, uint64_t c = 1) {
		counts[l] += c;
	}
	//! Adds every count of `other` (order-independent: the result never depends on thread count).
	void Merge(const CellCounts &other);
	//! The cells sorted by label (= left-to-right order, all labels at one depth).
	std::vector<Cell> Sorted() const;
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
