// Concurrency test of src/core under ThreadSanitizer (`make test_threads`): 8 threads label points against one
// shared Paving and must agree with a single-threaded pass. No DuckDB needed.
#include "rp_core.hpp"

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
	return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
