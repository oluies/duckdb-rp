//! The model checked against itself (no DuckDB): model::fast_path, the heap-based path P7 uses for large leaf sets,
//! must give the same steps as model::path, the direct one P1 uses, on P1's cases; model::state_at must give each
//! step's leaves.
use rp_ephyra::gen::{cases, Case, Coord};
use rp_ephyra::{close, model};
use std::collections::BTreeMap;

fn check(c: &Case) {
    let mut cells: BTreeMap<u128, u64> = BTreeMap::new();
    for r in c.rows.iter().flatten() {
        let x: Option<Vec<f64>> = r.iter().map(|v| if let Coord::V(x) = v { Some(*x) } else { None }).collect();
        if let Some(l) = x.and_then(|x| model::cell(&x, &c.lo, &c.hi, c.depth)) {
            *cells.entry(l).or_default() += 1;
        }
    }
    let n: u64 = cells.values().sum();
    ephyra::cover(n > 0, "non-empty histogram");
    if n == 0 {
        return; // no path to compare
    }
    let leaves = model::build_leaves(&cells, c.depth, c.prio, c.threshold);
    let root = model::root_volume(&c.lo, &c.hi);
    let slow = model::path(&leaves, n, c.depth, root, c.prio);
    let (fast, merges) = model::fast_path(&leaves, n, root, c.prio);
    assert_eq!(slow.len(), fast.len(), "path length");
    assert_eq!(merges.len() + 1, fast.len(), "one merge a step");
    // a running sum is exact to about epsilon times the largest terms it has carried along the path, not times the
    // current value (deep cells: tiny volumes, huge LOO terms that cancel), so the tolerances scale with the path's
    // largest magnitudes, as P1's do (NOTES.md, first round)
    let ll_scale = slow.iter().map(|s| s.ll_mag).fold(1.0, f64::max);
    let loo_scale = slow.iter().map(|s| s.loo_mag).fold(1.0, f64::max);
    for (k, (s, f)) in slow.iter().zip(&fast).enumerate() {
        assert_eq!(s.n_leaves, f.n_leaves, "step {k}: n_leaves");
        assert!(close(s.loglik, f.loglik, 1e-12, 1e-13 * ll_scale), "step {k}: loglik {} vs {}", s.loglik, f.loglik);
        match (s.loocv, f.loocv) {
            (None, None) => {},
            (Some(a), Some(b)) => assert!(close(a, b, 1e-12, 1e-13 * loo_scale), "step {k}: loocv {a} vs {b}"),
            _ => panic!("step {k}: loocv defined on one side only"),
        }
        let mut want = s.leaves.clone();
        want.sort();
        assert_eq!(model::state_at(&leaves, &merges, k), want, "step {k}: leaves");
    }
}

#[ephyra::test(gen = cases(60), tests = 2000)]
fn model_fast_path_equals_path(c: Case) {
    check(&c);
}
