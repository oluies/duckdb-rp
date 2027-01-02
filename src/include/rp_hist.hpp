// rp core: the histogram (cells at depth D, the adaptive tree's leaves) and its binary format.
// No DuckDB headers. NOTES.md, Sections 3-4 and Decisions.
#pragma once

#include "rp_core.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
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
//! 64-bit key -> count, open addressing with linear probing: no allocation per entry (a std::unordered_map
//! allocates and frees a node per cell, which dominated rp_histogram at large D). Key 0 marks an empty slot; labels
//! are >= 1. Grows by doubling at 80% load: 10^8 cells fit 2^27 slots (2 GiB) rather than 2^28.
class FlatMap64 {
public:
	//! The count of `key`, inserted as 0 if absent. The reference is valid until the next call.
	uint64_t &operator[](uint64_t key) {
		if ((size_ + 1) * 5 > slots_.size() * 4) {
			Grow();
		}
		size_t i = Hash(key ^ salt_) & (slots_.size() - 1);
		while (slots_[i].first != key) {
			if (slots_[i].first == 0) {
				slots_[i].first = key;
				size_++;
				break;
			}
			i = (i + 1) & (slots_.size() - 1);
		}
		return slots_[i].second;
	}
	//! The count of `key`, or nullptr if absent (key 0, the empty-slot marker, is never present). Valid until the next
	//! non-const call: operator[] and Reserve can reallocate even when they add nothing.
	const uint64_t *Find(uint64_t key) const {
		const size_t i = Slot(key);
		return i == kNoSlot ? nullptr : &slots_[i].second;
	}
	//! Removes `key`; false if it was absent. Backward-shift deletion: the entries after it in its probe run move up,
	//! so the table needs no tombstones and Find stays exact. Below 10% load the table halves.
	bool Erase(uint64_t key);
	//! Room for n entries without growing. Erase can halve the table again, so reserve before erasing.
	void Reserve(size_t n);
	template <class F>
	void ForEach(F f) const {
		for (const auto &s : slots_) {
			if (s.first) {
				f(s.first, s.second);
			}
		}
	}
	size_t size() const {
		return size_;
	}
	//! The heap bytes of its table (the slots; 16 bytes each).
	size_t Bytes() const {
		return slots_.capacity() * sizeof(slots_[0]);
	}
	//! Whether inserting one more key doubles the table (operator[] on a new key).
	bool Full() const {
		return (size_ + 1) * 5 > slots_.size() * 4;
	}
	//! The bytes of the table after that doubling (both tables are held while it rehashes).
	size_t GrownBytes() const {
		return (slots_.empty() ? 16 : slots_.size() * 2) * sizeof(std::pair<uint64_t, uint64_t>);
	}
	void clear() {
		std::vector<std::pair<uint64_t, uint64_t>>().swap(slots_);
		size_ = 0;
	}

private:
	//! splitmix64's finalizer: labels at one depth differ in their low bits, so they are mixed before masking.
	RP_WRAPS_ON_PURPOSE static size_t Hash(uint64_t x) {
		x ^= x >> 30u;
		x *= 0xbf58476d1ce4e5b9ULL;
		x ^= x >> 27u;
		x *= 0x94d049bb133111ebULL;
		return size_t(x ^ (x >> 31u));
	}
	static constexpr size_t kNoSlot = SIZE_MAX;
	//! The slot holding `key`, or kNoSlot.
	size_t Slot(uint64_t key) const {
		if (key == 0 || slots_.empty()) {
			return kNoSlot;
		}
		const size_t mask = slots_.size() - 1;
		for (size_t i = Hash(key ^ salt_) & mask;; i = (i + 1) & mask) {
			if (slots_[i].first == key) {
				return i;
			}
			if (slots_[i].first == 0) {
				return kNoSlot;
			}
		}
	}
	void ShiftBack(size_t hole); //!< fills the hole left by an erased entry, then empties the last slot moved from
	void ShrinkIfSparse();
	void Grow();
	void Rehash(size_t slots); //!< slots: a power of two holding size_ at under 80% load

	//! Each table hashes with its own salt. Merging walks one table slot by slot, in its hash order; with one hash
	//! for all, those keys land on the target's existing clusters and probing grows quadratically (a merge of
	//! 10^8 cells took minutes). The salt makes the layouts unrelated; the contents do not depend on it.
	static uint64_t NextSalt();

	std::vector<std::pair<uint64_t, uint64_t>> slots_;
	size_t size_ = 0;
	uint64_t salt_ = NextSalt();
};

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

	//! Called before the counts grow, with their bytes at the peak of that growth (a flat table's doubling: both
	//! tables; the switch to the dense array: the array and the table). It may throw to refuse: the table has not
	//! grown then, though in Add the cell that triggered the switch is already counted. rp_histogram reserves the
	//! bytes in DuckDB's buffer pool.
	using Grow = std::function<void(size_t peak_bytes)>;
	void OnGrow(Grow grow) {
		grow_ = std::move(grow);
	}

	void Add(const Label &l) {
		if (!dense_.empty()) {
			AddDense(l);
			return;
		}
		BeforeInsert(l);
		uint64_t &c = l.hi == 0 ? flat_[l.lo] : map_[l];
		distinct_ += c == 0;
		c++;
		if (distinct_ >= dense_from_) {
			ToDense();
		}
	}
	//! Adds every count of `other` (order-independent: the result never depends on thread count).
	void Merge(const CellCounts &other);
	//! Takes over `other`'s counts. For flat tables of a depth that is never dense (27..63) it only keeps
	//! `other`'s tables, in O(1), for Sorted to merge in parallel; otherwise it is Merge. `other` is left empty.
	void Absorb(CellCounts &&other);
	//! The cells sorted by label (= left-to-right order, all labels at one depth). With tables kept by Absorb,
	//! merges them on up to `threads` threads: partitions by the high bits of the label, then sorts and sums each
	//! partition (checked additions; a wrap throws).
	std::vector<Cell> Sorted(unsigned threads = 1) const;
	//! Distinct cells counted so far; with tables kept by Absorb an upper bound (cells in two tables count twice).
	uint64_t Distinct() const {
		return distinct_;
	}
	//! Whether Absorb kept tables to merge (Distinct() is then an upper bound).
	bool HasParts() const {
		return !parts_.empty();
	}
	bool IsDense() const {
		return !dense_.empty();
	}
	//! Its heap bytes now, in O(number of kept tables): the flat table, the tables kept by Absorb, the dense array,
	//! and the deep-label map (its nodes estimated at kMapNodeBytes each). Grows only at a table's doubling, the
	//! switch to the array, or a new deep label; the caller counts it against memory_limit (rp_histogram).
	size_t Bytes() const;
	static constexpr size_t kMapNodeBytes = 64; //!< an unordered_map node of (Label, count): key, value, link, hash

	uint64_t skipped = 0;

private:
	void BeforeInsert(const Label &l) const {
		if (grow_ && l.hi == 0 && flat_.Full()) {
			grow_(Bytes() + flat_.GrownBytes());
		}
	}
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
			flat_.ForEach([&f](uint64_t key, uint64_t c) { f(Label {0, key}, c); });
			for (const auto &part : parts_) {
				part.ForEach([&f](uint64_t key, uint64_t c) { f(Label {0, key}, c); });
			}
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
	bool CanKeepParts(const CellCounts &other) const;
	std::vector<Cell> MergeParts(unsigned threads) const;
	void ToDense();

	int depth_;
	uint64_t dense_from_; //!< distinct cells at which the map becomes an array (UINT64_MAX: never)
	uint64_t distinct_ = 0;
	FlatMap64 flat_;                                     //!< labels of depth <= 63 (hi == 0)
	std::vector<FlatMap64> parts_;                       //!< other states' tables, kept by Absorb
	std::unordered_map<Label, uint64_t, LabelHash> map_; //!< deeper labels
	std::vector<uint64_t> dense_;
	Grow grow_;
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
	bool has_cells = true;    //!< false: the cells were dropped (keep_cells := false), the tree stands alone
	//! The axis rule (NOTES.md, Section 21): the nodes split along an axis other than rho_0's (the first widest side
	//! of the node's own box), sorted by label. Empty: every node splits along rho_0's axis, the paving's order.
	//! Labels and leaves are positions in the rule's tree; a histogram with a rule keeps no cells.
	std::vector<std::pair<Label, int>> rule;

	//! Frees the cells and keeps the tree: enough for densities, leaves, the path and selection, not for merging.
	void DropCells() {
		std::vector<Cell>().swap(cells);
		has_cells = false;
	}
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
	//! The depth-D cell holding x: CellOf, or CellOfRule under the histogram's axis rule.
	bool Locate(const double *x, double *work, Label *out) const;

private:
	const Histogram &h_;
	std::vector<Label> starts_;
	std::unordered_map<Label, int, LabelHash> rule_;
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
