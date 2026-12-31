// The coarsening path and model selection (rp_coarsen.hpp).
#include "rp_coarsen.hpp"
#include "rp_mde.hpp"
#include "rp_sum.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>

namespace rp {

namespace {

//! A leaf's terms of the log-likelihood and the LOO-CV score.
struct Terms {
	double loglik, loocv;
};

Terms LeafTerms(uint64_t count, double volume, uint64_t n) {
	// written so that no intermediate overflows for huge volumes (no n * volume, no c * c * ...)
	const double c = double(count), total = double(n);
	const double loglik = c * (std::log(c) - std::log(total) - std::log(volume));
	const double share = c / total;
	const double dtotsq = share * share / volume;
	const double douts = share * ((c - 1) / (total - 1)) / volume;
	return Terms {loglik, dtotsq - 2 * douts};
}

double Priority(const Params &params, uint64_t count, uint64_t n, int depth) {
	if (params.priority == Priority::SEB) {
		return double(count);
	}
	return (1.0 - double(count) / double(n)) * std::ldexp(1.0, -depth);
}

//! A cherry in the queue. Ties of priority go to the leftmost cherry, as in SparkDensityTree v0.2.0
//! (cherryMergeOrder, CHANGES-2026.md fix 7): start is the cherry's leftmost depth-D cell, distinct for disjoint
//! cherries, and on equal starts (an ancestor and its descendant) the ancestor, with the smaller label, comes
//! first, as in its leftRightOrd (fix 3). NOTES.md, Section 15.
struct Candidate {
	double priority;
	Label start;
	Label label;
	bool operator>(const Candidate &o) const {
		if (priority != o.priority) {
			return priority > o.priority;
		}
		return start != o.start ? o.start < start : o.label < label;
	}
};

//! The current leaves: label -> count. Labels of depth <= 63 (hi == 0, every tree with D <= 63) go in an
//! open-addressed FlatMap64, whose lookups probe a few adjacent slots of one array (a miss, the common case here,
//! reads more than a hit) and chase no node; deeper ones in a std::unordered_map.
//! rp_select spent about half its time in the node-based std::unordered_map this replaces.
class LeafCounts {
public:
	void Reserve(size_t n) {
		flat_.Reserve(n);
	}
	const uint64_t *Find(const Label &l) const {
		if (l.hi == 0) {
			return flat_.Find(l.lo);
		}
		auto it = deep_.find(l);
		return it == deep_.end() ? nullptr : &it->second;
	}
	void Set(const Label &l, uint64_t count) {
		(l.hi == 0 ? flat_[l.lo] : deep_[l]) = count;
	}
	void Erase(const Label &l) {
		if (l.hi == 0) {
			flat_.Erase(l.lo);
		} else {
			deep_.erase(l);
		}
	}
	//! Leaf `child` becomes its `parent`, with the same count: a lone leaf moving up. Between two deep labels the map
	//! node is re-keyed, not freed and allocated again (sparse trees at large D are mostly such steps).
	void Move(const Label &child, const Label &parent, uint64_t count) {
		if (child.hi != 0 && parent.hi != 0) {
			auto node = deep_.extract(child);
			node.key() = parent;
			deep_.insert(std::move(node));
			return;
		}
		Erase(child);
		Set(parent, count);
	}
	size_t size() const {
		return flat_.size() + deep_.size();
	}
	template <class F>
	void ForEach(F f) const {
		flat_.ForEach([&f](uint64_t key, uint64_t count) { f(Label {0, key}, count); });
		for (const auto &kv : deep_) {
			f(kv.first, kv.second);
		}
	}

private:
	FlatMap64 flat_;
	std::unordered_map<Label, uint64_t, LabelHash> deep_;
};

//! The current leaves and the cherries by priority. A merge costs O(log leaves), so a long chain of lone-leaf
//! merges (a sparse tree at large D has tens of steps per leaf) stays cheap.
//!
//! Merges only move leaves up within their own subtree, so a subtree holds a current leaf exactly when it held an
//! original one: "is this subtree empty?" is a binary search in the original leaves' starts, never updated.
class Coarsener {
public:
	Coarsener(const Histogram &h, double tau) : h_(h), tau_(tau) {
		std::vector<Label> parents;
		parents.reserve(h.leaves.size());
		starts_.reserve(h.leaves.size());
		// the flat table only: deeper leaves go in the map, and merges only shrink the count
		const auto shallow = [](const Leaf &l) {
			return l.label.hi == 0;
		};
		counts_.Reserve(size_t(std::count_if(h.leaves.begin(), h.leaves.end(), shallow)));
		for (const auto &leaf : h.leaves) { // left to right, so the starts come sorted
			Insert(leaf.label, leaf.count);
			starts_.push_back(Start(leaf.label));
			parents.push_back(leaf.label.Ancestor(1));
		}
		std::sort(parents.begin(), parents.end());
		parents.erase(std::unique(parents.begin(), parents.end()), parents.end());
		for (const auto &p : parents) {
			PushIfCherry(p); // after init a node becomes a cherry at most once, so no further deduplication
		}
	}
	bool Done() const {
		return !has_next_ && queue_.empty();
	}
	PathStep Current(int64_t step, Label merged) const {
		const double n_leaves = double(counts_.size());
		const double loocv = h_.n < 2 ? std::numeric_limits<double>::quiet_NaN() : loocv_.Value();
		return PathStep {step, int64_t(counts_.size()), loglik_.Value(), n_leaves / tau_, loocv, merged};
	}
	//! Merges the cherry of least priority; returns its label.
	Label MergeNext() {
		Label p;
		if (has_next_) {
			p = next_.label;
			has_next_ = false;
		} else {
			p = queue_.top().label;
			queue_.pop();
		}
		Merge(p);
		PushIfCherry(p.Ancestor(1));
		return p;
	}
	//! Merges the given cherry: its leaf children become one leaf p.
	void Merge(const Label &p) {
		const uint64_t *left = counts_.Find(p.Child(0)), *right = counts_.Find(p.Child(1));
		if ((left == nullptr) != (right == nullptr)) { // a lone leaf moves up
			const Label child = p.Child(left != nullptr ? 0 : 1);
			const uint64_t count = left != nullptr ? *left : *right;
			AddTerms(child, count, -1);
			counts_.Move(child, p, count);
			AddTerms(p, count, +1); // the order of the terms is the one before Move: the sums stay bit for bit
			return;
		}
		uint64_t count = 0;
		for (unsigned bit = 0; bit < 2; bit++) {
			count += Erase(p.Child(bit));
		}
		Insert(p, count);
	}
	std::vector<Leaf> Leaves() const {
		std::vector<Leaf> out;
		out.reserve(counts_.size());
		counts_.ForEach([&out](const Label &l, uint64_t count) { out.push_back(Leaf {l, count}); });
		std::sort(out.begin(), out.end(),
		          [this](const Leaf &a, const Leaf &b) { return Start(a.label) < Start(b.label); });
		return out;
	}

private:
	Label Start(const Label &l) const {
		return l.Shl(h_.paving.depth - l.Depth());
	}
	void Insert(const Label &l, uint64_t count) {
		counts_.Set(l, count);
		AddTerms(l, count, +1);
	}
	//! Removes leaf l if it is one; returns its count (0 if it was not a leaf).
	uint64_t Erase(const Label &l) {
		const uint64_t *found = counts_.Find(l);
		if (found == nullptr) {
			return 0;
		}
		const uint64_t count = *found;
		AddTerms(l, count, -1);
		counts_.Erase(l);
		return count;
	}
	void AddTerms(const Label &l, uint64_t count, int sign) {
		const Terms t = LeafTerms(count, h_.paving.VolumeAt(l.Depth()), h_.n);
		loglik_.Add(sign * t.loglik);
		loocv_.Add(sign * t.loocv);
	}
	//! Whether some current leaf lies in the subtree of c (c itself included): whether an original one did.
	bool AnyLeafIn(const Label &c) const {
		auto it = std::lower_bound(starts_.begin(), starts_.end(), Start(c));
		return it != starts_.end() && it->Ancestor(h_.paving.depth - c.Depth()) == c;
	}
	//! Adds child c's count to its parent's; false if c has leaves below it (the parent is not a cherry yet).
	bool ChildCount(const Label &c, uint64_t &count) const {
		if (const uint64_t *found = counts_.Find(c)) {
			count += *found;
			return true;
		}
		return !AnyLeafIn(c);
	}
	//! p is a cherry when each child is a leaf or has no leaf below it.
	void PushIfCherry(const Label &p) {
		if (p.IsZero() || counts_.Find(p) != nullptr) {
			return;
		}
		uint64_t count = 0;
		if (ChildCount(p.Child(0), count) && ChildCount(p.Child(1), count)) {
			Push(Candidate {Priority(h_.params, count, h_.n, p.Depth()), Start(p), p});
		}
	}
	//! Queues a cherry. The least one is kept out of the heap while it beats the heap's top, so a chain of
	//! lone-leaf merges goes straight up without heap traffic; extraction stays least-first.
	void Push(const Candidate &c) {
		if (has_next_) {
			const bool c_first = next_ > c;
			queue_.push(c_first ? next_ : c);
			next_ = c_first ? c : next_;
		} else if (queue_.empty() || queue_.top() > c) {
			next_ = c;
			has_next_ = true;
		} else {
			queue_.push(c);
		}
	}

	const Histogram &h_;
	const double tau_;
	LeafCounts counts_;
	std::vector<Label> starts_; //!< leftmost depth-D descendants of the original leaves, sorted
	std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue_;
	Candidate next_ {0, Label {0, 0}, Label {0, 0}};
	bool has_next_ = false;
	Sum loglik_, loocv_;
};

bool Better(const PathStep &s, const PathStep &best, SelectMethod method) {
	return method == SelectMethod::LOOCV ? s.loocv < best.loocv : s.loglik - s.penalty > best.loglik - best.penalty;
}

//! Asks `interrupted` every 4096 steps.
void CheckInterrupt(const Interrupted &interrupted, size_t step) {
	if ((step & 4095u) == 0 && interrupted && interrupted()) {
		throw InterruptedError();
	}
}

void CheckTau(double tau) {
	if (!(tau > 0)) {
		throw Error("rp: tau must be positive");
	}
}

} // namespace

std::vector<PathStep> CoarseningPath(const Histogram &h, double tau, const Interrupted &interrupted) {
	CheckTau(tau);
	Coarsener c(h, tau);
	std::vector<PathStep> path {c.Current(0, Label::Root())};
	while (!c.Done()) {
		CheckInterrupt(interrupted, path.size());
		const Label merged = c.MergeNext();
		path.push_back(c.Current(int64_t(path.size()), merged));
	}
	return path;
}

SelectMethod ParseSelectMethod(const std::string &name) {
	std::string lower(name);
	std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) { return std::tolower(ch); });
	if (lower == "loocv" || lower == "loo") {
		return SelectMethod::LOOCV;
	}
	if (lower == "penalised" || lower == "penalized" || lower == "pl") {
		return SelectMethod::PENALISED;
	}
	throw Error("rp: method must be 'loocv', 'penalised', 'mde' or 'mde_exact', not '" + name + "'");
}

size_t SelectStep(const std::vector<PathStep> &path, SelectMethod method) {
	size_t best = 0;
	for (size_t i = 1; i < path.size(); i++) {
		best = Better(path[i], path[best], method) ? i : best;
	}
	return best;
}

Histogram SelectHistogram(const Histogram &h, SelectMethod method, double tau, const Interrupted &interrupted) {
	CheckTau(tau);
	Histogram out = h;
	PathStep best {};
	{
		// pass 1: the best step, without keeping the path (it can have as many steps as the tree has nodes)
		Coarsener scan(h, tau);
		best = scan.Current(0, Label::Root());
		int64_t last = 0;
		for (int64_t step = 1; !scan.Done(); step++) {
			CheckInterrupt(interrupted, size_t(step));
			scan.MergeNext();
			const PathStep s = scan.Current(step, Label::Root());
			best = Better(s, best, method) ? s : best;
			last = step;
		}
		if (best.step == 0) {
			return out; // the histogram as it is
		}
		if (best.step == last) {
			out.leaves = scan.Leaves(); // pass 1 ended in the best state: no replay
			return out;
		}
	} // pass 1's tables are freed before pass 2 builds its own
	// pass 2: the same merges again, up to it (the order is deterministic)
	Coarsener replay(h, tau);
	for (int64_t step = 0; step < best.step; step++) {
		CheckInterrupt(interrupted, size_t(step));
		replay.MergeNext();
	}
	out.leaves = replay.Leaves();
	return out;
}

std::vector<std::vector<Leaf>> LeavesAt(const Histogram &h, const std::vector<PathStep> &path,
                                        const std::vector<size_t> &steps, const Interrupted &interrupted) {
	std::vector<size_t> order(steps.size());
	for (size_t i = 0; i < order.size(); i++) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&steps](size_t a, size_t b) { return steps[a] < steps[b]; });
	std::vector<std::vector<Leaf>> out(steps.size());
	Coarsener c(h, 1.0);
	size_t done = 0; // merges replayed so far
	for (size_t i : order) {
		for (; done < steps[i] && done + 1 < path.size(); done++) {
			CheckInterrupt(interrupted, done + 1);
			c.Merge(path[done + 1].merged);
		}
		out[i] = c.Leaves();
	}
	return out;
}

Histogram CoarsenTo(const Histogram &h, const std::vector<PathStep> &path, size_t steps) {
	Coarsener c(h, 1.0);
	for (size_t i = 1; i <= steps && i < path.size(); i++) {
		c.Merge(path[i].merged);
	}
	Histogram out = h;
	out.leaves = c.Leaves();
	return out;
}

} // namespace rp
