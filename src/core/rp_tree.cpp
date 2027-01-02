// Priorities and the top-down tree build from the (label_D, count) table (rp_hist.hpp).
#include "rp_hist.hpp"

#include "rp_axisrule.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <exception>
#include <iterator>
#include <mutex>
#include <thread>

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
	Rehash(slots_.empty() ? 16 : slots_.size() * 2);
}

void FlatMap64::Rehash(size_t slots) {
	std::vector<std::pair<uint64_t, uint64_t>> old(slots);
	old.swap(slots_);
	size_ = 0;
	for (const auto &s : old) {
		if (s.first) {
			(*this)[s.first] = s.second;
		}
	}
}

void FlatMap64::Reserve(size_t n) {
	size_t slots = std::max<size_t>(16, slots_.size());
	while ((n + 1) * 5 > slots * 4) {
		slots *= 2;
	}
	if (slots != slots_.size()) {
		Rehash(slots);
	}
}

bool FlatMap64::Erase(uint64_t key) {
	const size_t i = Slot(key);
	if (i == kNoSlot) {
		return false;
	}
	ShiftBack(i);
	size_--;
	ShrinkIfSparse();
	return true;
}

//! Whether `home` lies cyclically in (i, j].
static bool InCyclicRange(size_t i, size_t home, size_t j) {
	return i <= j ? (i < home && home <= j) : (i < home || home <= j);
}

void FlatMap64::ShiftBack(size_t hole) {
	// An entry j further along the run moves into the hole unless its home slot lies cyclically in (hole, j]: then it
	// is still reachable from its home without passing the hole.
	const size_t mask = slots_.size() - 1;
	for (size_t j = (hole + 1) & mask; slots_[j].first != 0; j = (j + 1) & mask) {
		if (!InCyclicRange(hole, Hash(slots_[j].first ^ salt_) & mask, j)) {
			slots_[hole] = slots_[j];
			hole = j;
		}
	}
	slots_[hole] = {0, 0};
}

void FlatMap64::ShrinkIfSparse() {
	// shrink below 10% load, to 20%: a table that only loses entries (the coarsener's leaves) gives memory back as it
	// goes; growth at 80% keeps the two apart, so alternating inserts and erasures cannot rehash on every call
	if (slots_.size() > 16 && size_ * 10 < slots_.size()) {
		Rehash(slots_.size() / 2);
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

size_t CellCounts::Bytes() const {
	size_t bytes = flat_.Bytes() + dense_.capacity() * sizeof(uint64_t);
	if (!map_.empty()) { // an empty map holds no heap (libstdc++ still reports one inline bucket)
		bytes += map_.size() * kMapNodeBytes + map_.bucket_count() * sizeof(void *);
	}
	for (const auto &p : parts_) {
		bytes += p.Bytes();
	}
	return bytes;
}

void CellCounts::AddCount(const Label &l, uint64_t c) {
	if (dense_.empty()) {
		BeforeInsert(l);
	}
	uint64_t &slot = !dense_.empty() ? dense_[Index(l)] : l.hi == 0 ? flat_[l.lo] : map_[l];
	distinct_ += slot == 0 && c != 0;
	slot = AddCounts(slot, c);
}

void CellCounts::ToDense() {
	if (grow_) { // a refusal throws out of here, and the query ends; dense_from_ is left as it was
		grow_(Bytes() + (size_t(1) << unsigned(depth_)) * sizeof(uint64_t));
	}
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

namespace {

using Entry = std::pair<uint64_t, uint64_t>;

//! Runs f(i) for i in [0, n) on up to `threads` threads; rethrows the first exception a call threw.
template <class F>
void ParallelFor(size_t n, unsigned threads, F f) {
	std::atomic<size_t> next {0};
	std::exception_ptr error;
	std::mutex error_lock;
	auto work = [&]() {
		for (size_t i = next++; i < n; i = next++) {
			try {
				f(i);
			} catch (...) {
				std::lock_guard<std::mutex> guard(error_lock);
				error = error ? error : std::current_exception();
			}
		}
	};
	std::vector<std::thread> pool;
	for (unsigned t = 1; t < std::min<size_t>(threads, n); t++) {
		pool.emplace_back(work);
	}
	work();
	for (auto &th : pool) {
		th.join();
	}
	if (error) {
		std::rethrow_exception(error);
	}
}

//! Sums the counts of equal keys in a sorted run (checked); returns the number of distinct keys, moved to the front.
size_t SumRuns(Entry *begin, Entry *end) {
	size_t w = 0;
	for (Entry *r = begin; r != end; r++) {
		if (w > 0 && begin[w - 1].first == r->first) {
			begin[w - 1].second = AddCounts(begin[w - 1].second, r->second);
		} else {
			begin[w++] = *r;
		}
	}
	return w;
}

//! The parallel merge of several flat tables: one partition per range of label high bits, so that partitions are
//! sorted, summed and written independently and come out in label order.
class PartsMerge {
public:
	PartsMerge(std::vector<const FlatMap64 *> tables, unsigned threads)
	    : tables_(std::move(tables)), threads_(threads) {
	}
	std::vector<Cell> Run() {
		Partition();
		ParallelFor(parts_, threads_,
		            [this](size_t p) { unique_[p] = SumRuns(SortPartition(p), entries_.data() + start_[p + 1]); });
		return Write();
	}

private:
	static constexpr unsigned kBits = 10; //!< up to 1024 partitions
	size_t PartOf(uint64_t key) const {
		return size_t(key >> shift_);
	}
	void Partition() {
		uint64_t all = 0;
		for (const auto *t : tables_) {
			t->ForEach([&all](uint64_t key, uint64_t) { all |= key; });
		}
		unsigned width = 0;
		while (width < 64 && (all >> width) != 0) {
			width++;
		}
		shift_ = width > kBits ? width - kBits : 0;
		parts_ = size_t(all >> shift_) + 1;
		Scatter();
	}
	//! Counts entries per (table, partition), then each table writes its entries to its own slots.
	void Scatter() {
		std::vector<std::vector<size_t>> count(tables_.size(), std::vector<size_t>(parts_, 0));
		ParallelFor(tables_.size(), threads_,
		            [&](size_t t) { tables_[t]->ForEach([&](uint64_t key, uint64_t) { count[t][PartOf(key)]++; }); });
		start_.assign(parts_ + 1, 0);
		std::vector<std::vector<size_t>> at(tables_.size(), std::vector<size_t>(parts_, 0));
		for (size_t p = 0; p < parts_; p++) {
			size_t pos = start_[p];
			for (size_t t = 0; t < tables_.size(); t++) {
				at[t][p] = pos;
				pos += count[t][p];
			}
			start_[p + 1] = pos;
		}
		entries_.resize(start_[parts_]);
		ParallelFor(tables_.size(), threads_, [&](size_t t) {
			tables_[t]->ForEach([&](uint64_t key, uint64_t c) { entries_[at[t][PartOf(key)]++] = Entry {key, c}; });
		});
		unique_.assign(parts_, 0);
	}
	Entry *SortPartition(size_t p) {
		Entry *b = entries_.data() + start_[p], *e = entries_.data() + start_[p + 1];
		std::sort(b, e, [](const Entry &x, const Entry &y) { return x.first < y.first; });
		return b;
	}
	std::vector<Cell> Write() {
		std::vector<size_t> out(parts_ + 1, 0);
		for (size_t p = 0; p < parts_; p++) {
			out[p + 1] = out[p] + unique_[p];
		}
		std::vector<Cell> cells(out[parts_]);
		ParallelFor(parts_, threads_, [&](size_t p) {
			for (size_t i = 0; i < unique_[p]; i++) {
				const Entry &x = entries_[start_[p] + i];
				cells[out[p] + i] = Cell {Label {0, x.first}, x.second};
			}
		});
		return cells;
	}

	std::vector<const FlatMap64 *> tables_;
	unsigned threads_;
	unsigned shift_ = 0;
	size_t parts_ = 0;
	std::vector<size_t> start_, unique_;
	std::vector<Entry> entries_;
};

} // namespace

bool CellCounts::CanKeepParts(const CellCounts &other) const {
	return depth_ > kDenseMaxDepth && depth_ <= 63 && depth_ == other.depth_ && dense_.empty() &&
	       other.dense_.empty() && map_.empty() && other.map_.empty();
}

void CellCounts::Absorb(CellCounts &&other) {
	CellCounts taken = std::move(other); // the caller's state is ours now; `other` is left empty
	other = CellCounts();
	if (!CanKeepParts(taken)) {
		Merge(taken);
		return;
	}
	if (taken.flat_.size()) {
		parts_.push_back(std::move(taken.flat_));
	}
	for (auto &p : taken.parts_) {
		parts_.push_back(std::move(p));
	}
	distinct_ = AddCounts(distinct_, taken.distinct_);
	skipped = AddCounts(skipped, taken.skipped);
}

std::vector<Cell> CellCounts::MergeParts(unsigned threads) const {
	std::vector<const FlatMap64 *> tables {&flat_};
	size_t entries = flat_.size();
	for (const auto &p : parts_) {
		tables.push_back(&p);
		entries += p.size();
	}
	// threads cost more than they save on small merges (many GROUP BY states of a few thousand cells)
	const unsigned use = entries < (size_t(1) << 20u) ? 1u : std::max(1u, threads);
	return PartsMerge(std::move(tables), use).Run();
}

std::vector<Cell> CellCounts::Sorted(unsigned threads) const {
	if (!parts_.empty()) {
		return MergeParts(threads);
	}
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

//! The axis rule: labels of nodes above depth D, strictly increasing, axes in 0 .. d-1.
static void CheckRule(const Histogram &h) {
	for (size_t i = 0; i < h.rule.size(); i++) {
		const auto &e = h.rule[i];
		if (e.first.IsZero() || e.first.Depth() >= h.paving.depth || (i > 0 && !(h.rule[i - 1].first < e.first))) {
			throw Error("rp: rule labels must be distinct, sorted and above depth D");
		}
		if (e.second < 0 || e.second >= h.paving.d) {
			throw Error("rp: rule axis " + std::to_string(e.second) + " is not in 0 .. dim - 1");
		}
	}
}

void Validate(const Histogram &h) {
	if (std::isnan(h.params.threshold)) {
		throw Error("rp: threshold must not be NaN");
	}
	if (!h.rule.empty()) { // depth-D cells are rho_0's: they do not tile a rule's leaves
		throw Error("rp: a histogram with an axis rule keeps no cells");
	}
	CheckCells(h.cells, h.paving.depth, h.n);
	CheckLeaves(h.cells, h.leaves, h.paving.depth);
}

void ValidateTree(const Histogram &h) {
	if (std::isnan(h.params.threshold)) {
		throw Error("rp: threshold must not be NaN");
	}
	CheckRule(h);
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
	rule_.reserve(h.rule.size());
	for (const auto &e : h.rule) {
		rule_.emplace(e.first, e.second);
	}
}

bool LeafIndex::Locate(const double *x, double *work, Label *out) const {
	return h_.rule.empty() ? CellOf(h_.paving, x, work, out) : CellOfRule(h_.paving, rule_, x, work, out);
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
	int64_t i = index.Locate(x, work, &cell) ? index.Find(cell) : -1;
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
	if (!a.has_cells || !b.has_cells) {
		throw Error("rp: histograms to merge need their cells (keep_cells := true, axes := 'widest')");
	}
	if (a.params.priority != b.params.priority || a.params.threshold != b.params.threshold) {
		throw Error("rp: histograms to merge need the same priority and threshold");
	}
	return MakeHistogram(a.paving, a.params, MergeCells(a.cells, b.cells), a.skipped + b.skipped, interrupted);
}

} // namespace rp
