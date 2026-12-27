//! Cases: a root box, a depth, a priority and threshold, tau, and rows of points, valid by construction.
//! Values are chosen to discriminate (NOTES.md): exact split midpoints (where >= and > differ), the box's edges
//! and the doubles just outside, NaN, infinities, NULL coordinates and NULL rows, and duplicates so that counts
//! cross the threshold.
use crate::model::{split_order, Prio};
use ephyra::prelude::*;
use std::ops::ControlFlow;

#[derive(Clone, Debug, PartialEq)]
pub enum Coord {
    V(f64),
    Null,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub lo: Vec<f64>,
    pub hi: Vec<f64>,
    pub depth: u32,
    pub prio: Prio,
    pub threshold: f64,
    pub tau: f64,
    /// None is a NULL row.
    pub rows: Vec<Option<Vec<Coord>>>,
}

pub fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let b = x.to_bits();
    f64::from_bits(if x > 0.0 { b + 1 } else { b - 1 })
}

pub fn next_down(x: f64) -> f64 {
    -next_up(-x)
}

/// The midpoints along a random path of `k` splits: (axis, mid) for each level.
fn mids(g: &mut Source, lo: &[f64], hi: &[f64], k: u32) -> Vec<(usize, f64)> {
    let (mut low, mut high) = (lo.to_vec(), hi.to_vec());
    split_order(lo, hi, k)
        .into_iter()
        .map(|a| {
            let mid = (low[a] + high[a]) / 2.0;
            if g.bool() {
                low[a] = mid;
            } else {
                high[a] = mid;
            }
            (a, mid)
        })
        .collect()
}

fn coord(g: &mut Source, axis: usize, lo: &[f64], hi: &[f64], depth: u32) -> Coord {
    let (l, h) = (lo[axis], hi[axis]);
    match g.int(0u32..=99) {
        0..=2 => Coord::Null,
        3 => Coord::V(f64::NAN),
        4 => Coord::V(*g.pick(&[f64::INFINITY, f64::NEG_INFINITY])),
        5..=9 => Coord::V(*g.pick(&[l, h])),
        10..=12 => Coord::V(*g.pick(&[next_down(l), next_up(h)])),
        13..=44 => {
            // an exact midpoint on this axis, or the double next to it
            let k = g.int(1u32..=depth.clamp(1, 24));
            let ms: Vec<f64> = mids(g, lo, hi, k).into_iter().filter(|(a, _)| *a == axis).map(|(_, m)| m).collect();
            let m = if ms.is_empty() { (l + h) / 2.0 } else { ms[g.index(ms.len())] };
            Coord::V(match g.int(0u32..=3) {
                0 => next_up(m),
                1 => next_down(m),
                _ => m,
            })
        },
        _ => Coord::V(l + (h - l) * g.f64()),
    }
}

fn point(g: &mut Source, lo: &[f64], hi: &[f64], depth: u32) -> Option<Vec<Coord>> {
    if g.int(0u32..=29) == 0 {
        return None;
    }
    Some((0..lo.len()).map(|a| coord(g, a, lo, hi, depth)).collect())
}

fn root_box(g: &mut Source, d: usize) -> (Vec<f64>, Vec<f64>) {
    let lo: Vec<f64> = (0..d).map(|_| *g.pick(&[0.0, 0.0, -1.0, 0.25, -1e6, 1e3, -3.5])).collect();
    let hi = lo
        .iter()
        .map(|l| {
            let w = match g.int(0u32..=9) {
                0 => 1e-3,
                1 => 1e6,
                2..=3 => 0.5 + 9.5 * g.f64(),
                _ => *g.pick(&[1.0, 2.0, 3.0, 0.5]),
            };
            l + w
        })
        .collect();
    (lo, hi)
}

fn depth(g: &mut Source) -> u32 {
    match g.int(0u32..=9) {
        0 => *g.pick(&[0u32, 1, 2, 127]),
        1..=2 => g.int(20u32..=64),
        _ => g.int(1u32..=16),
    }
}

pub fn case(g: &mut Source, max_rows: usize) -> Case {
    let d = *g.pick(&[1usize, 1, 2, 2, 2, 3, 4]);
    let (lo, hi) = root_box(g, d);
    let depth = depth(g);
    let (prio, threshold) = rule(g);
    let tau = *g.pick(&[1.0, 1.0, 0.5, 2.0, 0.1, 10.0]);
    let rows = rows(g, &lo, &hi, depth, max_rows);
    Case { lo, hi, depth, prio, threshold, tau, rows }
}

fn rule(g: &mut Source) -> (Prio, f64) {
    let prio = *g.pick(&[Prio::Seb, Prio::Seb, Prio::Spc]);
    let threshold = match prio {
        Prio::Seb => *g.pick(&[0.0, 1.0, 1.0, 2.0, 3.0, 5.0, 10.0, 0.5, 2.5]),
        Prio::Spc => *g.pick(&[0.0, 1e-4, 1e-3, 0.01, 0.1, 0.3]),
    };
    (prio, threshold)
}

/// A small pool of distinct points, then rows drawn from it (duplicates cross thresholds).
fn rows(g: &mut Source, lo: &[f64], hi: &[f64], depth: u32, max_rows: usize) -> Vec<Option<Vec<Coord>>> {
    let pool: Vec<Option<Vec<Coord>>> = (0..g.int(1usize..=12)).map(|_| point(g, lo, hi, depth)).collect();
    let n = g.int(0usize..=max_rows);
    (0..n).map(|_| pool[g.index(pool.len())].clone()).collect()
}

/// Two cases on one root box (P8, rp_l1_distance): the second has its own D, priority, threshold and points.
pub fn pair(g: &mut Source, max_rows: usize) -> (Case, Case) {
    let a = case(g, max_rows);
    let depth = depth(g);
    let (prio, threshold) = rule(g);
    let rows = rows(g, &a.lo, &a.hi, depth, max_rows);
    let b = Case { lo: a.lo.clone(), hi: a.hi.clone(), depth, prio, threshold, tau: 1.0, rows };
    (a, b)
}

/// Shrinks either side's rows (and depth) by shrink_case, the box kept.
pub fn shrink_pair(p: &(Case, Case), visit: &mut dyn FnMut((Case, Case)) -> ControlFlow<()>) -> ControlFlow<()> {
    shrink_case(&p.0, &mut |a| visit((a, p.1.clone())))?;
    shrink_case(&p.1, &mut |b| visit((p.0.clone(), b)))
}

pub fn pairs(max_rows: usize) -> impl Gen<Value = (Case, Case)> {
    (move |g: &mut Source| pair(g, max_rows)).with_shrink(shrink_pair)
}

pub fn shrink_case(c: &Case, visit: &mut dyn FnMut(Case) -> ControlFlow<()>) -> ControlFlow<()> {
    // fewer rows: halves, then one at a time
    if c.rows.len() > 1 {
        visit(Case { rows: c.rows[..c.rows.len() / 2].to_vec(), ..c.clone() })?;
        visit(Case { rows: c.rows[c.rows.len() / 2..].to_vec(), ..c.clone() })?;
    }
    for i in 0..c.rows.len() {
        let mut rows = c.rows.clone();
        rows.remove(i);
        visit(Case { rows, ..c.clone() })?;
    }
    if c.depth > 1 {
        visit(Case { depth: c.depth / 2, ..c.clone() })?;
        visit(Case { depth: c.depth - 1, ..c.clone() })?;
    }
    if c.tau != 1.0 {
        visit(Case { tau: 1.0, ..c.clone() })?;
    }
    ControlFlow::Continue(())
}

pub fn cases(max_rows: usize) -> impl Gen<Value = Case> {
    (move |g: &mut Source| case(g, max_rows)).with_shrink(shrink_case)
}

/// A DOUBLE literal that DuckDB parses exactly (a string cast: correctly rounded, unlike a long DECIMAL).
pub fn dbl(x: f64) -> String {
    if x.is_nan() {
        "'nan'::DOUBLE".into()
    } else if x.is_infinite() {
        format!("'{}inf'::DOUBLE", if x < 0.0 { "-" } else { "" })
    } else {
        format!("'{x:?}'::DOUBLE")
    }
}

pub fn list(xs: &[f64]) -> String {
    format!("[{}]::DOUBLE[]", xs.iter().map(|x| dbl(*x)).collect::<Vec<_>>().join(", "))
}

fn row_sql(r: &Option<Vec<Coord>>) -> String {
    match r {
        None => "NULL::DOUBLE[]".into(),
        Some(cs) => format!(
            "[{}]::DOUBLE[]",
            cs.iter()
                .map(|c| match c {
                    Coord::Null => "NULL::DOUBLE".into(),
                    Coord::V(x) => dbl(*x),
                })
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

impl Case {
    /// CREATE TABLE pts (i, x) with the rows.
    pub fn table_sql(&self) -> String {
        if self.rows.is_empty() {
            return "CREATE TABLE pts (i INTEGER, x DOUBLE[])".into();
        }
        let values: Vec<String> = self.rows.iter().enumerate().map(|(i, r)| format!("({i}, {})", row_sql(r))).collect();
        format!("CREATE TABLE pts AS SELECT * FROM (VALUES {}) t(i, x)", values.join(", "))
    }
    /// The rp_histogram call's geometry and parameters, after x.
    pub fn args(&self) -> String {
        format!("{}, {}, {}, priority := '{}', threshold := {}", list(&self.lo), list(&self.hi), self.depth, self.prio.sql(), dbl(self.threshold))
    }
}
