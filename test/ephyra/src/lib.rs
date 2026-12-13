//! Property-based tests of the rp DuckDB extension (NOTES.md): a driver for the duckdb CLI, an independent
//! model of rp, and the case generator.
pub mod driver;
pub mod gen;
pub mod model;

/// x and y agree to `rel` relative, or within `abs` absolutely.
pub fn close(x: f64, y: f64, rel: f64, abs: f64) -> bool {
    x == y || (x - y).abs() <= abs.max(rel * x.abs().max(y.abs()))
}
