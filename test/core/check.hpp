// Minimal check macros shared by the core tests (no test framework: the core has no dependencies).
#pragma once

#include "rp_core.hpp"

#include <cstdio>

extern int g_failures;
extern int g_checks;

#define CHECK(cond)                                                                                                    \
	do {                                                                                                               \
		g_checks++;                                                                                                    \
		if (!(cond)) {                                                                                                 \
			g_failures++;                                                                                              \
			std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);                              \
		}                                                                                                              \
	} while (0)

#define CHECK_THROWS(stmt)                                                                                             \
	do {                                                                                                               \
		bool thrown = false;                                                                                           \
		try {                                                                                                          \
			stmt;                                                                                                      \
		} catch (const rp::Error &) {                                                                                  \
			thrown = true;                                                                                             \
		}                                                                                                              \
		CHECK(thrown);                                                                                                 \
	} while (0)
