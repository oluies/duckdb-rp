// Running a query from inside a function, on an internal connection of the caller's database: shared by
// rp_histogram_stream (its counting query) and rp_density_scan (a histogram given as a query string). Such a query
// sees committed tables only, not the caller's temporary tables or uncommitted changes.
#pragma once

#include "duckdb.hpp"
#include "duckdb/common/enums/query_result_state.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"

namespace duckdb {

//! Overload priority for InternalConnection: the first viable overload wins.
struct Preferred {};
struct Fallback {
	Fallback(Preferred) { // NOLINT(google-explicit-constructor): the conversion ranks the overloads
	}
};

//! DuckDB 2.0.1+: an internal connection of the caller's, so its interrupts and deadline reach the query.
template <class CONTEXT>
auto InternalConnection(CONTEXT &context, Preferred) -> decltype(Connection::CreateInternal(context)) {
	return Connection::CreateInternal(context);
}

//! DuckDB 2.0.0 has only CreateInternal(DatabaseInstance &): the query itself does not see the caller's interrupts;
//! RunToEnd checks them between tasks.
template <class CONTEXT>
Connection InternalConnection(CONTEXT &context, Fallback) {
	return Connection::CreateInternal(*context.db);
}

//! Runs a submitted query to its end one task at a time, checking the caller's interrupt and deadline (which
//! throw InterruptException) between tasks; a blocking Execute would not return until the query is done.
inline void RunToEnd(ClientContext &context, Connection &con, QueryResult &result) {
	result.Materialize();
	auto state = QueryResultState::NOT_READY;
	while (!IsTerminal(state = result.ExecuteTask())) {
		try {
			context.BlockingInterruptCheck();
		} catch (...) {
			// the tasks still running on other threads check only their own connection's interrupt
			con.Interrupt();
			throw;
		}
		if (state != QueryResultState::NOT_READY) {
			// the remaining tasks run on other threads: a bounded wait, woken when a task completes
			result.WaitForTask();
		}
	}
}

//! An interrupted query (on 2.0.1+ the caller's interrupt and deadline also reach the query itself) is rethrown
//! as it is; any other failure becomes an error naming the function.
inline void ThrowIfFailed(QueryResult &result, const char *function) {
	if (!result.HasError()) {
		return;
	}
	if (result.GetErrorType() == ExceptionType::INTERRUPT) {
		result.ThrowError();
	}
	throw InvalidInputException("%s: %s", function, result.GetError());
}

//! Fails unless the user's query returns exactly one column; `what` says what it must return.
inline void CheckOneColumn(Connection &con, const string &query, const char *function, const char *what) {
	auto shape = con.Prepare("SELECT * FROM (" + query + ") LIMIT 0");
	if (shape->HasError()) {
		throw InvalidInputException("%s: %s", function, shape->GetError());
	}
	if (shape->ColumnCount() != 1) {
		throw InvalidInputException("%s: %s, not %llu", function, what, shape->ColumnCount());
	}
}

} // namespace duckdb
