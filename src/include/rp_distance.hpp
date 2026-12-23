// rp core: the L1 distance between two histograms on the same root box (NOTES.md, Section 16). No DuckDB headers.
#pragma once

#include "rp_hist.hpp"

#include <string>
#include <vector>

namespace rp {

//! The partition the two densities are compared on: each region at the finer of the two leaves covering it (the
//! exact integral of |f_a - f_b|), or at the coarser, each histogram's count summed over it.
enum class L1At { FINER, COARSER };

//! "finer" or "coarser" (any case); throws Error otherwise, naming `who`, the SQL function.
L1At ParseL1At(const std::string &name, const std::string &who = "rp_l1_distance");

//! One piece of the comparison. A piece is a cell, except a remainder: the part of a leaf outside the other
//! histogram's leaves below it (at := finer), which carries the leaf's label and the volume left over.
struct L1Piece {
	Label label;
	int depth;
	double volume;
	double density_a, density_b;
	double contribution; //!< the piece's share of the distance: |P_a - P_b| over the piece
	bool remainder;
};

//! The integral of |f_a - f_b| over the root box, in [0, 2]. Needs the same root box (D may differ) and n > 0 in
//! both; throws Error otherwise. Computed from counts, n and depths only: the root volume cancels.
double L1Distance(const Histogram &a, const Histogram &b, L1At at);

//! The pieces, left to right by where they end; their contributions add up to L1Distance (up to rounding).
std::vector<L1Piece> L1Parts(const Histogram &a, const Histogram &b, L1At at);

} // namespace rp
