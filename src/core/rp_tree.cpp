// Priorities and the top-down tree build from the (label_D, count) table (rp_hist.hpp).
#include "rp_hist.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <iterator>

namespace rp {

//! a + b, or Error if it does not fit in 64 bits.
static uint64_t AddCounts(uint64_t a, uint64_t b) {
	if (b > UINT64_MAX - a) {
		throw Error("rp: counts overflow 64 bits");
	}
	return a + b;
}

Priority ParsePriority(const std::string &name) {
	std::string lower(name);
	std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return std::tolower(c); });
	if (lower == "seb") {
		return Priority::SEB;
	}
	if (lower == "spc") {
		return Priority::SPC;
	}
	throw Error("rp: priority must be 'seb' or 'spc', not '" + name + "'");
}

const char *PriorityName(Priority p) {
	return p == Priority::SEB ? "seb" : "spc";
}

double DefaultThreshold(Priority p) {
	return p == Priority::SEB ? 10.0 : 0.001;
}

bool ShouldSplit(const Params &params, uint64_t count, uint64_t n, int depth) {
	if (params.priority == Priority::SEB) {
		return double(count) > params.threshold;
	}
	// SPC: count > n/2 (written without overflow), else (1 - c/n) vol / root_vol with vol / root_vol = 2^-depth.
	// Without the n/2 term the root (priority 0) would never split (NOTES.md, Decisions 2).
	if (count > n - count) {
		return true;
	}
	return (1.0 - double(count) / double(n)) * std::ldexp(1.0, -depth) > params.threshold;
}

uint64_t FlatMap64::NextSalt() {
	static std::atomic<uint64_t> next {0x9E3779B97F4A7C15ULL};
	return next.fetch_add(0xD1B54A32D192ED03ULL, std::memory_order_relaxed); // wraps on purpose (atomic: no UB)
}

void FlatMap64::Grow() {
	std::vector<std::pair<uint64_t, uint64_t>> old(slots_.empty() ? 16 : slots_.size() * 2);
	old.swap(slots_);
	size_ = 0;
	for (const auto &s : old) {
		if (s.first) {
			(*this)[s.first] = s.second;
		}
	}
}

CellCounts::CellCounts(int depth, uint64_t dense_from) : depth_(depth) {
	if (depth < 0 || depth > kDenseMaxDepth) {
		dense_from_ = UINT64_MAX;
	} else {
		dense_from_ = dense_from ? dense_from : std::max<uint64_t>(1, (uint64_t(1) << unsigned(depth)) / 8);
	}
}

size_t CellCounts::Index(const Label &l) const {
	// a depth-D label (D <= 26) is 2^D + index, index < 2^D
	const uint64_t base = uint64_t(1) << unsigned(depth_);
	if (l.hi != 0 || l.lo < base || l.lo - base >= dense_.size()) {
		throw Error("rp: cell label not at the histogram's depth");
	}
	return size_t(l.lo - base);
}

void CellCounts::AddCount(const Label &l, uint64_t c) {
	uint64_t &slot = !dense_.empty() ? dense_[Index(l)] : l.hi == 0 ? flat_[l.lo] : map_[l];
	distinct_ += slot == 0 && c != 0;
	slot = AddCounts(slot, c);
}

void CellCounts::ToDense() {
	dense_from_ = UINT64_MAX;
	try {
		dense_.assign(size_t(1) << unsigned(depth_), 0);
	} catch (const std::bad_alloc &) {
		dense_.clear(); // stay a map
		return;
	}
	flat_.ForEach([this](uint64_t key, uint64_t c) { dense_[Index(Label {0, key})] = c; });
	for (const auto &kv : map_) {
		dense_[Index(kv.first)] = kv.second;
	}
	flat_.clear();
	std::unordered_map<Label, uint64_t, LabelHash>().swap(map_);
}

void CellCounts::Merge(const CellCounts &other) {
	if (other.IsDense() && !IsDense() && depth_ == other.depth_) {
		ToDense(); // the other side is an array already: add into one
	}
	other.ForEach([this](const Label &l, uint64_t c) { AddCount(l, c); });
	if (!IsDense() && distinct_ >= dense_from_) {
		ToDense();
	}
	skipped = AddCounts(skipped, other.skipped);
}

//! Sorts (key, count) pairs by key with an LSD radix sort, 16 bits a pass, over the bits the keys use: a linear
//! number of passes over the data, where std::sort of tens of millions of cells was a single-threaded bottleneck.
static void RadixSort(std::vector<std::pair<uint64_t, uint64_t>> &v) {
	uint64_t all = 0;
	for (const auto &p : v) {
		all |= p.first;
	}
	std::vector<std::pair<uint64_t, uint64_t>> tmp(v.size());
	for (unsigned shift = 0; shift < 64 && (all >> shift) != 0; shift += 16) {
		std::vector<size_t> start(65537, 0);
		for (const auto &p : v) {
			start[((p.first >> shift) & 0xFFFFu) + 1]++;
		}
		for (size_t b = 1; b < start.size(); b++) {
			start[b] += start[b - 1];
		}
		for (const auto &p : v) {
			tmp[start[(p.first >> shift) & 0xFFFFu]++] = p;
		}
		v.swap(tmp);
	}
}

std::vector<Cell> CellCounts::Sorted() const {
	std::vector<Cell> cells;
	cells.reserve(size_t(distinct_));
	if (!IsDense() && map_.empty()) { // all labels fit 64 bits: radix sort on them
		std::vector<std::pair<uint64_t, uint64_t>> pairs;
		pairs.reserve(size_t(distinct_));
		flat_.ForEach([&pairs](uint64_t key, uint64_t c) { pairs.emplace_back(key, c); });
		RadixSort(pairs);
		for (const auto &p : pairs) {
			cells.push_back(Cell {Label {0, p.first}, p.second});
		}
		return cells;
	}
	ForEach([&cells](const Label &l, uint64_t c) { cells.push_back(Cell {l, c}); });
	if (!IsDense()) { // an array is in label order already
		std::sort(cells.begin(), cells.end(), [](const Cell &a, const Cell &b) { return a.label < b.label; });
	}
	return cells;
}

namespace {

//! The recursion of BuildLeaves over ranges of the sorted cells.
class TreeBuilder {
public:
	TreeBuilder(const std::vector<Cell> &cells, int max_depth, const Params &params, const Interrupted &interrupted)
	    : cells_(cells), max_depth_(max_depth), params_(params), interrupted_(interrupted),
	      prefix_(cells.size() + 1, 0) {
		for (size_t i = 0; i < cells.size(); i++) {
			prefix_[i + 1] = prefix_[i] + cells[i].count;
		}
	}
	std::vector<Leaf> Run() {
		if (!cells_.empty()) {
			Build(0, cells_.size(), Label::Root(), 0);
		}
		return std::move(leaves_);
	}

private:
	void Build(size_t begin, size_t end, const Label &node, int depth) {
		CheckInterrupt();
		const uint64_t count = prefix_[end] - prefix_[begin];
		if (depth == max_depth_ || !ShouldSplit(params_, count, prefix_.back(), depth)) {
			leaves_.push_back(Leaf {node, count});
			return;
		}
		// within the node's range, left-child cells come first: bit (D - depth - 1) of the label is 0
		const int shift = max_depth_ - depth - 1;
		auto first = cells_.begin() + std::ptrdiff_t(begin);
		auto mid = std::partition_point(first, cells_.begin() + std::ptrdiff_t(end),
		                                [shift](const Cell &c) { return !c.label.Ancestor(shift).IsRight(); });
		const size_t split = size_t(mid - cells_.begin());
		if (split > begin) {
			Build(begin, split, node.Child(0), depth + 1);
		}
		if (split < end) {
			Build(split, end, node.Child(1), depth + 1);
		}
	}
	void CheckInterrupt() {
		if (interrupted_ && (++visited_ & 4095u) == 0 && interrupted_()) {
			throw InterruptedError();
		}
	}

	const std::vector<Cell> &cells_;
	const int max_depth_;
	const Params &params_;
	const Interrupted &interrupted_;
	std::vector<uint64_t> prefix_;
	std::vector<Leaf> leaves_;
	uint64_t visited_ = 0;
};

} // namespace

std::vector<Leaf> BuildLeaves(const std::vector<Cell> &cells, int max_depth, const Params &params,
                              const Interrupted &interrupted) {
	return TreeBuilder(cells, max_depth, params, interrupted).Run();
}

Histogram MakeHistogram(Paving paving, Params params, std::vector<Cell> cells, uint64_t skipped,
                        const Interrupted &interrupted) {
	Histogram h;
	h.paving = std::move(paving);
	h.params = params;
	h.skipped = skipped;
	for (const auto &c : cells) {
		h.n += c.count;
	}
	h.cells = std::move(cells);
	h.leaves = BuildLeaves(h.cells, h.paving.depth, h.params, interrupted);
	return h;
}

//! Whether `leaf` is `cell`'s ancestor or equal (cell at depth max_depth).
static bool Covers(const Leaf &leaf, const Cell &cell, int max_depth) {
	return cell.label.Ancestor(max_depth - leaf.Depth()) == leaf.label;
}

//! The last depth-D descendant of l: its leftmost one with the low (D - depth) bits set.
static Label LastDescendant(const Label &l, int max_depth) {
	const int k = max_depth - l.Depth();
	const Label start = l.Shl(k);
	const Label ones = k >= 64 ? Label {(k == 64 ? 0 : (~uint64_t(0) >> unsigned(128 - k))), ~uint64_t(0)}
	                           : Label {0, k == 0 ? 0 : (~uint64_t(0) >> unsigned(64 - k))};
	return Label {start.hi | ones.hi, start.lo | ones.lo};
}

//! A leaf must be a node (label >= 1) no deeper than D, holding points.
static void CheckLeaf(const Leaf &leaf, int max_depth) {
	if (leaf.label.IsZero() || leaf.Depth() > max_depth || leaf.count == 0) {
		throw Error("rp: invalid leaf (label 0, deeper than D, or empty)");
	}
}

static size_t ConsumeLeaf(const std::vector<Cell> &cells, size_t i, const Leaf &leaf, int max_depth) {
	uint64_t sum = 0;
	for (; i < cells.size() && Covers(leaf, cells[i], max_depth); i++) {
		sum = AddCounts(sum, cells[i].count);
	}
	if (sum != leaf.count) {
		throw Error("rp: leaves do not partition the cells (a leaf's count differs from its cells')");
	}
	return i;
}

//! Leaf j is valid and starts after leaf j - 1 ends: otherwise leaves could overlap (a leaf and its ancestor).
static void CheckLeafInOrder(const std::vector<Leaf> &leaves, size_t j, int max_depth) {
	CheckLeaf(leaves[j], max_depth); // before any range is computed from its label
	if (j && !(LastDescendant(leaves[j - 1].label, max_depth) < leaves[j].label.Shl(max_depth - leaves[j].Depth()))) {
		throw Error("rp: leaves overlap or are out of order");
	}
}

void CheckLeaves(const std::vector<Cell> &cells, const std::vector<Leaf> &leaves, int max_depth) {
	// cells are sorted and leaves left to right, so each leaf consumes the next run of cells
	size_t i = 0;
	for (size_t j = 0; j < leaves.size(); j++) {
		CheckLeafInOrder(leaves, j, max_depth);
		i = ConsumeLeaf(cells, i, leaves[j], max_depth);
	}
	if (i != cells.size()) {
		throw Error("rp: leaves do not partition the cells (cells left over, or leaves out of order)");
	}
}

//! Whether cell i is at depth D, non-empty, and after cell i - 1.
static bool CellInOrder(const std::vector<Cell> &cells, size_t i, int max_depth) {
	const Cell &c = cells[i];
	return c.label.Depth() == max_depth && c.count != 0 && (i == 0 || cells[i - 1].label < c.label);
}

//! The cells' counts sum to n, which fits the STRUCT's BIGINT.
static void CheckTotal(uint64_t sum, uint64_t n) {
	if (sum != n) {
		throw Error("rp: cell counts do not sum to n");
	}
	if (n > uint64_t(INT64_MAX)) {
		throw Error("rp: n exceeds the BIGINT range of the histogram STRUCT");
	}
}

static void CheckCells(const std::vector<Cell> &cells, int max_depth, uint64_t n) {
	uint64_t sum = 0;
	for (size_t i = 0; i < cells.size(); i++) {
		if (!CellInOrder(cells, i, max_depth)) {
			throw Error("rp: cells must be distinct, sorted, at depth D and non-empty");
		}
		sum = AddCounts(sum, cells[i].count);
	}
	CheckTotal(sum, n);
}

void Validate(const Histogram &h) {
	if (std::isnan(h.params.threshold)) {
		throw Error("rp: threshold must not be NaN");
	}
	CheckCells(h.cells, h.paving.depth, h.n);
	CheckLeaves(h.cells, h.leaves, h.paving.depth);
}

void ValidateTree(const Histogram &h) {
	if (std::isnan(h.params.threshold)) {
		throw Error("rp: threshold must not be NaN");
	}
	uint64_t sum = 0;
	for (size_t j = 0; j < h.leaves.size(); j++) {
		CheckLeafInOrder(h.leaves, j, h.paving.depth);
		sum = AddCounts(sum, h.leaves[j].count);
	}
	if (sum != h.n) {
		throw Error("rp: leaf counts do not sum to n");
	}
	if (h.n > uint64_t(INT64_MAX)) {
		throw Error("rp: n exceeds the BIGINT range of the histogram STRUCT");
	}
}

LeafIndex::LeafIndex(const Histogram &h) : h_(h) {
	starts_.reserve(h.leaves.size());
	for (const auto &leaf : h.leaves) {
		starts_.push_back(leaf.label.Shl(h.paving.depth - leaf.Depth()));
	}
}

int64_t LeafIndex::Find(const Label &cell) const {
	auto it = std::upper_bound(starts_.begin(), starts_.end(), cell);
	if (it == starts_.begin()) {
		return -1;
	}
	const int64_t i = int64_t(it - starts_.begin()) - 1;
	const Leaf &leaf = h_.leaves[size_t(i)];
	return cell.Ancestor(h_.paving.depth - leaf.Depth()) == leaf.label ? i : -1;
}

bool DensityAt(const Histogram &h, const LeafIndex &index, const double *x, double *work, double *out) {
	for (int i = 0; i < h.paving.d; i++) {
		if (std::isnan(x[i])) {
			return false;
		}
	}
	Label cell;
	int64_t i = rp::CellOf(h.paving, x, work, &cell) ? index.Find(cell) : -1;
	*out = i < 0 ? 0.0 : h.Density(h.leaves[size_t(i)]);
	return true;
}

//! Two sorted cell lists merged, counts added on equal labels.
static std::vector<Cell> MergeCells(const std::vector<Cell> &a, const std::vector<Cell> &b) {
	// both are sorted and distinct: merge straight into the result, then add the counts of equal neighbours (at
	// most two per label) in place, so only one list of cells is ever held
	std::vector<Cell> out;
	out.reserve(a.size() + b.size());
	std::merge(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out),
	           [](const Cell &x, const Cell &y) { return x.label < y.label; });
	size_t w = 0;
	for (size_t r = 0; r < out.size(); r++) {
		if (w > 0 && out[w - 1].label == out[r].label) {
			out[w - 1].count = AddCounts(out[w - 1].count, out[r].count);
		} else {
			out[w++] = out[r];
		}
	}
	out.resize(w);
	return out;
}

Histogram MergeHistograms(const Histogram &a, const Histogram &b, const Interrupted &interrupted) {
	if (!a.paving.SameGeometry(b.paving)) {
		throw Error("rp: histograms to merge need the same root box (lo, hi) and depth D");
	}
	if (a.params.priority != b.params.priority || a.params.threshold != b.params.threshold) {
		throw Error("rp: histograms to merge need the same priority and threshold");
	}
	return MakeHistogram(a.paving, a.params, MergeCells(a.cells, b.cells), a.skipped + b.skipped, interrupted);
}

} // namespace rp
