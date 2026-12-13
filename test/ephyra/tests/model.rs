//! P0 + P1 (NOTES.md): rp_cell, rp_histogram (n, n_skipped, cells, leaves with depth, volume and density),
//! rp_density, rp_coarsening_path and rp_select against the independent model in src/model.rs.
use rp_ephyra::driver::{check_crash, fail, Script, Section};
use rp_ephyra::gen::{cases, Case, Coord};
use rp_ephyra::{close, model};
use serde_json::Value;
use std::collections::BTreeMap;

fn rows(s: &Section, what: &str, c: &Case) -> Vec<Value> {
    if !s.errs.is_empty() {
        fail(&format!("p1:error:{what}"), &format!("{:?}\n{c:#?}", s.errs));
    }
    s.rows.iter().map(|r| serde_json::from_str(r).expect("a JSON row")).collect()
}

fn label(v: &Value) -> Option<u128> {
    v.as_str().map(|s| s.parse().expect("a label"))
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

/// The point of a row as f64s, or None for a NULL row or a NULL coordinate.
fn coords(r: &Option<Vec<Coord>>) -> Option<Vec<f64>> {
    r.as_ref()?.iter().map(|c| if let Coord::V(x) = c { Some(*x) } else { None }).collect()
}

fn check(c: &Case) {
    let mut s = Script::new();
    s.stmt(&c.table_sql());
    let s_cell = s.section(&format!(
        "SELECT i, rp_cell(x, {}, {}, {})::VARCHAR AS c FROM pts ORDER BY i",
        rp_ephyra::gen::list(&c.lo),
        rp_ephyra::gen::list(&c.hi),
        c.depth
    ));
    let s_hist = s.section(&format!("CREATE TABLE h AS SELECT rp_histogram(x, {}) AS h FROM pts", c.args()));
    let s_head = s.section("SELECT h IS NULL AS null, h.n AS n, h.n_skipped AS skipped FROM h");
    let s_cells = s.section("SELECT label::VARCHAR AS label, count FROM (SELECT unnest(h.cells, recursive := true) FROM h)");
    let s_leaves = s.section("SELECT label::VARCHAR AS label, depth, count, volume, density FROM rp_leaves((SELECT h FROM h))");
    let s_dens = s.section("SELECT i, rp_density((SELECT h FROM h), x) AS d FROM pts ORDER BY i");
    let s_path = s.section(&format!(
        "SELECT step, n_leaves, loglik, penalty, loocv_score FROM rp_coarsening_path((SELECT h FROM h), tau := {}) ORDER BY step",
        rp_ephyra::gen::dbl(c.tau)
    ));
    let s_loo = s.section("SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT rp_select(h) FROM h))");
    let s_pl = s.section(&format!(
        "SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT rp_select(h, method := 'penalised', tau := {}) FROM h))",
        rp_ephyra::gen::dbl(c.tau)
    ));
    let out = s.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() {
        fail("p1:setup", &format!("{:?}\n{}", out.pre.errs, out.script));
    }
    let sec = |i: usize| &out.sections[i];

    // labels
    let pts: Vec<Option<Vec<f64>>> = c.rows.iter().map(coords).collect();
    let want: Vec<Option<u128>> = pts.iter().map(|p| p.as_ref().and_then(|x| model::cell(x, &c.lo, &c.hi, c.depth))).collect();
    let got: Vec<Option<u128>> = rows(sec(s_cell), "rp_cell", c).iter().map(|r| label(&r["c"])).collect();
    if got != want {
        fail("p1:rp_cell", &format!("got {got:?}\nwant {want:?}\n{c:#?}"));
    }

    // the histogram
    rows(sec(s_hist), "rp_histogram", c);
    let mut cells: BTreeMap<u128, u64> = BTreeMap::new();
    for l in want.iter().flatten() {
        *cells.entry(*l).or_default() += 1;
    }
    let n: u64 = cells.values().sum();
    let skipped = c.rows.iter().zip(&want).filter(|(r, l)| r.is_some() && l.is_none()).count() as u64;
    let head = rows(sec(s_head), "head", c);
    assert_eq!(head.len(), 1);
    // docs, functions: NULL for no rows (or only NULL rows); rows with no point in the box give n = 0
    let any_rows = c.rows.iter().any(|r| r.is_some());
    if !any_rows {
        if head[0]["null"] != Value::Bool(true) {
            fail("p1:empty_not_null", &format!("{head:?}\n{c:#?}"));
        }
    } else if head[0]["n"].as_u64() != Some(n) || head[0]["skipped"].as_u64() != Some(skipped) {
        fail("p1:n_skipped", &format!("got {head:?}, want n {n} skipped {skipped}\n{c:#?}"));
    }
    let got_cells: Vec<(u128, u64)> =
        rows(sec(s_cells), "cells", c).iter().map(|r| (label(&r["label"]).unwrap(), r["count"].as_u64().unwrap())).collect();
    if got_cells != cells.iter().map(|(a, b)| (*a, *b)).collect::<Vec<_>>() {
        fail("p1:cells", &format!("got {got_cells:?}\nwant {cells:?}\n{c:#?}"));
    }
    let leaves = model::build_leaves(&cells, c.depth, c.prio, c.threshold);
    let root = model::root_volume(&c.lo, &c.hi);
    let got_leaves = rows(sec(s_leaves), "leaves", c);
    let pairs: Vec<(u128, u64)> = got_leaves.iter().map(|r| (label(&r["label"]).unwrap(), r["count"].as_u64().unwrap())).collect();
    if pairs != leaves {
        fail("p1:leaves", &format!("got {pairs:?}\nwant {leaves:?}\n{c:#?}"));
    }
    for r in &got_leaves {
        let (l, cnt) = (label(&r["label"]).unwrap(), r["count"].as_u64().unwrap());
        let v = model::volume(root, l);
        if r["depth"].as_u64() != Some(model::depth_of(l) as u64)
            || !close(num(&r["volume"]).unwrap(), v, 1e-12, 0.0)
            || !close(num(&r["density"]).unwrap(), model::density(cnt, n, v), 1e-12, 0.0)
        {
            fail("p1:leaf_values", &format!("{r}\nwant volume {v} density {}\n{c:#?}", model::density(cnt, n, v)));
        }
    }

    // reach: what the cases engaged
    ephyra::cover(n > 0, "non-empty histogram");
    ephyra::cover(n == 0 && any_rows, "rows but no point in the box (n = 0)");
    ephyra::cover(leaves.len() > 1, "the root split");
    ephyra::cover(leaves.iter().any(|(l, _)| model::depth_of(*l) == c.depth && c.depth > 0), "a leaf at depth D");
    ephyra::cover(skipped > 0, "rows skipped");
    ephyra::cover(cells.values().any(|v| *v > 1), "a cell holding several points");

    // densities at the rows
    let got_d = rows(sec(s_dens), "rp_density", c);
    for ((r, p), g) in c.rows.iter().zip(&pts).zip(&got_d) {
        let want_d = match p {
            None => None,
            Some(x) if x.iter().any(|v| v.is_nan()) => None,
            Some(x) => Some(match model::cell(x, &c.lo, &c.hi, c.depth) {
                None => 0.0,
                Some(cl) => leaves
                    .iter()
                    .find(|(l, _)| cl >> (c.depth - model::depth_of(*l)) == *l)
                    .map(|(l, cnt)| model::density(*cnt, n, model::volume(root, *l)))
                    .unwrap_or(0.0),
            }),
        };
        let got = num(&g["d"]);
        let ok = match (got, want_d) {
            (None, None) => true,
            (Some(a), Some(b)) => close(a, b, 1e-12, 0.0),
            _ => false,
        };
        if !ok {
            fail("p1:rp_density", &format!("row {r:?}: got {got:?}, want {want_d:?}\n{c:#?}"));
        }
    }

    // the coarsening path
    let path = if !any_rows { vec![] } else { model::path(&leaves, n, c.depth, root, c.prio) };
    let got_path = rows(sec(s_path), "path", c);
    if got_path.len() != path.len() {
        fail("p1:path_length", &format!("got {} steps, want {}\n{c:#?}", got_path.len(), path.len()));
    }
    ephyra::cover(path.len() > 3, "a path of more than 3 steps");
    // rp keeps the scores as running sums over the whole path: its error is about epsilon times the largest
    // terms carried so far (deep cells have tiny volumes, so huge LOO terms), not times the current value
    let ll_scale = path.iter().map(|s| s.ll_mag).fold(1.0, f64::max);
    let loo_scale = path.iter().map(|s| s.loo_mag).fold(0.0, f64::max);
    let scale = ll_scale;
    for (k, (g, m)) in got_path.iter().zip(&path).enumerate() {
        let loo_ok = match (num(&g["loocv_score"]), m.loocv) {
            (None, None) => true,
            (Some(a), Some(b)) => close(a, b, 1e-9, 1e-12 * loo_scale.max(1.0)),
            _ => false,
        };
        if g["n_leaves"].as_u64() != Some(m.n_leaves as u64)
            || !close(num(&g["loglik"]).unwrap(), m.loglik, 1e-9, 1e-12 * ll_scale)
            || !close(num(&g["penalty"]).unwrap(), m.n_leaves as f64 / c.tau, 1e-12, 0.0)
            || !loo_ok
        {
            fail("p1:path_step", &format!("step {k}: got {g}\nwant {m:?}\n{c:#?}"));
        }
    }

    // selection: the state rp picked must be one whose score is (within rounding) the best
    for (sec_i, penalised) in [(s_loo, false), (s_pl, true)] {
        let got: Vec<(u128, u64)> =
            rows(sec(sec_i), "rp_select", c).iter().map(|r| (label(&r["label"]).unwrap(), r["count"].as_u64().unwrap())).collect();
        if path.is_empty() {
            assert!(got.is_empty());
            continue;
        }
        let best = path.iter().filter_map(|s| model::score(s, penalised, c.tau)).fold(f64::NEG_INFINITY, f64::max);
        let chosen = path.iter().find(|s| s.leaves == got);
        let ok = match chosen {
            None => best == f64::NEG_INFINITY && got == path[0].leaves, // no scores (n < 2): the first state
            Some(s) => model::score(s, penalised, c.tau)
                .map_or(best == f64::NEG_INFINITY, |v| close(v, best, 1e-9, 1e-12 * if penalised { scale } else { loo_scale.max(1.0) })),
        };
        if !ok {
            fail(
                &format!("p1:rp_select_{}", if penalised { "penalised" } else { "loocv" }),
                &format!("got {got:?}\nbest score {best}\n{c:#?}"),
            );
        }
    }
}

#[ephyra::test(gen = cases(40), tests = 300)]
fn p1_model(c: Case) {
    check(&c);
}
