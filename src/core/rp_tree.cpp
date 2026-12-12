// Priorities and the top-down tree build from the (label_D, count) table (rp_hist.hpp).
#include "rp_hist.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace rp {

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

void CellCounts::Merge(const CellCounts &other) {
	for (const auto &kv : other.counts) {
		counts[kv.first] += kv.second;
	}
	skipped += other.skipped;
}

std::vector<Cell> CellCounts::Sorted() const {
	std::vector<Cell> cells;
	cells.reserve(counts.size());
	for (const auto &kv : counts) {
		cells.push_back(Cell {kv.first, kv.second});
	}
	std::sort(cells.begin(), cells.end(), [](const Cell &a, const Cell &b) { return a.label < b.label; });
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
		auto first = cells_.begin() + begin;
		auto mid = std::partition_point(first, cells_.begin() + end,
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
		if (interrupted_ && (++visited_ & 4095) == 0 && interrupted_()) {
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

static size_t ConsumeLeaf(const std::vector<Cell> &cells, size_t i, const Leaf &leaf, int max_depth) {
	if (leaf.Depth() > max_depth || leaf.count == 0) {
		throw Error("rp: invalid leaf (deeper than D or empty)");
	}
	uint64_t sum = 0;
	for (; i < cells.size() && Covers(leaf, cells[i], max_depth); i++) {
		sum += cells[i].count;
	}
	if (sum != leaf.count) {
		throw Error("rp: leaves do not partition the cells (a leaf's count differs from its cells')");
	}
	return i;
}

void CheckLeaves(const std::vector<Cell> &cells, const std::vector<Leaf> &leaves, int max_depth) {
	// cells are sorted and leaves left to right, so each leaf consumes the next run of cells
	size_t i = 0;
	for (const auto &leaf : leaves) {
		i = ConsumeLeaf(cells, i, leaf, max_depth);
	}
	if (i != cells.size()) {
		throw Error("rp: leaves do not partition the cells (cells left over, or leaves out of order)");
	}
}

} // namespace rp
