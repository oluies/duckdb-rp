// The versioned binary format (FORMAT.md): explicit little-endian, IEEE 754 doubles by bit pattern, so it is
// platform-independent and round-trips exactly. The reader trusts nothing: every size, order and sum is checked.
#include "rp_hist.hpp"

#include <cstring>

namespace rp {

static const char kMagic[4] = {'R', 'P', 'H', 'G'};
static const uint8_t kVersion = 1;
static const size_t kEntrySize = 24; // label low, label high, count

namespace {

class Writer {
public:
	void Bytes(const void *p, size_t len) {
		out_.append(static_cast<const char *>(p), len);
	}
	void U8(uint8_t v) {
		out_.push_back(char(v));
	}
	void U16(uint16_t v) {
		U8(uint8_t(v));
		U8(uint8_t(v >> 8));
	}
	void U32(uint32_t v) {
		U16(uint16_t(v));
		U16(uint16_t(v >> 16));
	}
	void U64(uint64_t v) {
		U32(uint32_t(v));
		U32(uint32_t(v >> 32));
	}
	void F64(double v) {
		uint64_t bits;
		std::memcpy(&bits, &v, sizeof bits);
		U64(bits);
	}
	void Entry(const Label &l, uint64_t count) {
		U64(l.lo);
		U64(l.hi);
		U64(count);
	}
	std::string Take() {
		return std::move(out_);
	}

private:
	std::string out_;
};

class Reader {
public:
	Reader(const uint8_t *data, size_t size) : p_(data), end_(data + size) {
	}
	void Need(size_t len) const {
		if (size_t(end_ - p_) < len) {
			throw Error("rp: blob is truncated");
		}
	}
	uint8_t U8() {
		Need(1);
		return *p_++;
	}
	uint16_t U16() {
		uint16_t lo = U8();
		return uint16_t(lo | uint16_t(U8()) << 8);
	}
	uint32_t U32() {
		uint32_t lo = U16();
		return lo | uint32_t(U16()) << 16;
	}
	uint64_t U64() {
		uint64_t lo = U32();
		return lo | uint64_t(U32()) << 32;
	}
	double F64() {
		uint64_t bits = U64();
		double v;
		std::memcpy(&v, &bits, sizeof v);
		return v;
	}
	//! A count of entries of `entry_size` bytes, checked against the bytes left.
	uint64_t Count(size_t entry_size) {
		uint64_t n = U64();
		if (n > size_t(end_ - p_) / entry_size) {
			throw Error("rp: blob is truncated (entry count larger than the data)");
		}
		return n;
	}
	bool AtEnd() const {
		return p_ == end_;
	}
	void Magic() {
		Need(4);
		if (std::memcmp(p_, kMagic, 4) != 0) {
			throw Error("rp: not an rp histogram blob (bad magic)");
		}
		p_ += 4;
	}

private:
	const uint8_t *p_;
	const uint8_t *end_;
};

std::vector<double> ReadDoubles(Reader &r, uint32_t count) {
	r.Need(size_t(count) * 8);
	std::vector<double> v(count);
	for (auto &x : v) {
		x = r.F64();
	}
	return v;
}

Label ReadLabel(Reader &r) {
	Label l;
	l.lo = r.U64();
	l.hi = r.U64();
	return l;
}

//! Sorted, strictly increasing, all at depth D, counts > 0, summing to n.
std::vector<Cell> ReadCells(Reader &r, int depth, uint64_t n) {
	std::vector<Cell> cells(r.Count(kEntrySize));
	uint64_t sum = 0;
	for (size_t i = 0; i < cells.size(); i++) {
		cells[i].label = ReadLabel(r);
		cells[i].count = r.U64();
		if (cells[i].label.Depth() != depth || cells[i].count == 0 || (i && !(cells[i - 1].label < cells[i].label))) {
			throw Error("rp: blob cells must be distinct, sorted, at depth D and non-empty");
		}
		sum += cells[i].count;
	}
	if (sum != n) {
		throw Error("rp: blob cell counts do not sum to n");
	}
	return cells;
}

std::vector<Leaf> ReadLeaves(Reader &r) {
	std::vector<Leaf> leaves(r.Count(kEntrySize));
	for (auto &leaf : leaves) {
		leaf.label = ReadLabel(r);
		leaf.count = r.U64();
		if (leaf.label.hi == 0 && leaf.label.lo == 0) {
			throw Error("rp: blob leaf label 0 is not a node");
		}
	}
	return leaves;
}

struct Header {
	Params params;
	uint32_t dim;
	uint32_t depth;
	uint64_t n;
	uint64_t skipped;
};

Header ReadHeader(Reader &r) {
	r.Magic();
	if (r.U8() != kVersion) {
		throw Error("rp: unsupported blob version (this build reads version 1)");
	}
	const uint8_t prio = r.U8();
	if (prio > uint8_t(Priority::SPC) || r.U16() != 0) {
		throw Error("rp: blob has an unknown priority or non-zero reserved bytes");
	}
	Header h;
	h.params.priority = Priority(prio);
	h.dim = r.U32();
	h.depth = r.U32();
	h.params.threshold = r.F64();
	h.n = r.U64();
	h.skipped = r.U64();
	if (h.dim == 0 || h.dim > (1u << 20) || h.depth > uint32_t(kMaxDepth)) {
		throw Error("rp: blob has an invalid dimension or depth");
	}
	return h;
}

} // namespace

std::string Serialize(const Histogram &h) {
	Writer w;
	w.Bytes(kMagic, 4);
	w.U8(kVersion);
	w.U8(uint8_t(h.params.priority));
	w.U16(0);
	w.U32(uint32_t(h.paving.d));
	w.U32(uint32_t(h.paving.depth));
	w.F64(h.params.threshold);
	w.U64(h.n);
	w.U64(h.skipped);
	for (double v : h.paving.lo) {
		w.F64(v);
	}
	for (double v : h.paving.hi) {
		w.F64(v);
	}
	w.U64(h.cells.size());
	for (const auto &c : h.cells) {
		w.Entry(c.label, c.count);
	}
	w.U64(h.leaves.size());
	for (const auto &l : h.leaves) {
		w.Entry(l.label, l.count);
	}
	return w.Take();
}

Histogram Deserialize(const uint8_t *data, size_t size) {
	Reader r(data, size);
	const Header hd = ReadHeader(r);
	const auto lo = ReadDoubles(r, hd.dim);
	const auto hi = ReadDoubles(r, hd.dim);
	Histogram h;
	h.paving = Paving::Make(lo.data(), hi.data(), int(hd.dim), int(hd.depth));
	h.params = hd.params;
	h.n = hd.n;
	h.skipped = hd.skipped;
	h.cells = ReadCells(r, int(hd.depth), hd.n);
	h.leaves = ReadLeaves(r);
	if (!r.AtEnd()) {
		throw Error("rp: blob has trailing bytes");
	}
	CheckLeaves(h.cells, h.leaves, h.paving.depth);
	return h;
}

} // namespace rp
