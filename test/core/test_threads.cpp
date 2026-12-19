// Concurrency test of src/core under ThreadSanitizer (`make test_threads`): 8 threads label points against one
// shared Paving and must agree with a single-threaded pass; then per-thread counts at depth 50, kept by
// CellCounts::Absorb, are merged on 8 threads and must equal one state's counts. No DuckDB needed.
#include "rp_core.hpp"
#include "rp_hist.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

static std::vector<rp::Label> LabelRange(const rp::Paving &p, const std::vector<double> &pts, size_t from, size_t to) {
	std::vector<double> work(2 * p.d);
	std::vector<rp::Label> out;
	for (size_t i = from; i < to; i++) {
		rp::Label lab;
		out.push_back(rp::CellOf(p, &pts[i * p.d], work.data(), &lab) ? lab : rp::Label {0, 0});
	}
	return out;
}

int main() {
	const int d = 3, depth = 100, threads = 8;
	const size_t n = 40000;
	double lo[d] = {-4, -4, -4}, hi[d] = {4, 4, 4};
	const rp::Paving p = rp::Paving::Make(lo, hi, d, depth);
	std::mt19937_64 rng(42);
	std::normal_distribution<double> normal(0, 1.5);
	std::vector<double> pts(n * d);
	for (auto &v : pts) {
		v = normal(rng);
	}
	const auto expected = LabelRange(p, pts, 0, n);
	std::vector<std::vector<rp::Label>> parts(threads);
	std::vector<std::thread> pool;
	for (int t = 0; t < threads; t++) {
		pool.emplace_back([&, t] { parts[t] = LabelRange(p, pts, n * t / threads, n * (t + 1) / threads); });
	}
	for (auto &th : pool) {
		th.join();
	}
	std::vector<rp::Label> got;
	for (auto &part : parts) {
		got.insert(got.end(), part.begin(), part.end());
	}
	const bool ok = got == expected;
	std::printf("test_threads: %zu points on %d threads: %s\n", n, threads, ok ? "identical" : "MISMATCH");

	// the parallel merge of per-thread counts (depth 50: flat tables, merged by Sorted on 8 threads)
	const rp::Paving p50 = rp::Paving::Make(lo, hi, d, 50);
	const auto labels = LabelRange(p50, pts, 0, n);
	rp::CellCounts one(50);
	std::vector<rp::CellCounts> per(threads, rp::CellCounts(50));
	for (size_t i = 0; i < n; i++) {
		if (!labels[i].IsZero()) {
			one.Add(labels[i]);
			per[i % threads].Add(labels[i]);
		}
	}
	for (int t = 1; t < threads; t++) {
		per[0].Absorb(std::move(per[t]));
	}
	const auto want = one.Sorted(), merged = per[0].Sorted(unsigned(threads));
	bool same = want.size() == merged.size();
	for (size_t i = 0; same && i < want.size(); i++) {
		same = want[i].label == merged[i].label && want[i].count == merged[i].count;
	}
	std::printf("test_threads: %zu cells merged on %d threads: %s\n", want.size(), threads,
	            same ? "identical" : "MISMATCH");
	return ok && same ? EXIT_SUCCESS : EXIT_FAILURE;
}
