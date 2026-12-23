// rp core: a Neumaier-compensated sum, for long sums of terms of mixed sign and size (the coarsening path's
// running scores, the L1 distance). No DuckDB headers.
#pragma once

#include <cmath>

namespace rp {

class Sum {
public:
	void Add(double x) {
		const double t = sum_ + x;
		comp_ += std::fabs(sum_) >= std::fabs(x) ? (sum_ - t) + x : (x - t) + sum_;
		sum_ = t;
	}
	double Value() const {
		return sum_ + comp_;
	}

private:
	double sum_ = 0, comp_ = 0;
};

} // namespace rp
