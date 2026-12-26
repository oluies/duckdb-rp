//! P0 + P3 (NOTES.md): malformed histograms, as mutated blobs and as mutated STRUCTs, given to every function
//! that takes one. Each call must either fail with an Invalid Input error or return something consistent: a
//! histogram it accepts has leaf counts summing to n and densities integrating to 1.
//!
//! FORMAT.md, "Validation on read": rp_from_blob "rejects with an error, and never crashes on, any blob that is
//! not exactly of this form"; docs, functions: "Functions that take a histogram validate it".
use ephyra::prelude::*;
use rp_ephyra::driver::{check_crash, fail, Out, Script};
use rp_ephyra::gen::{case, shrink_case, Case};
use rp_ephyra::model;

#[derive(Clone, Debug, PartialEq)]
enum BlobOp {
    Flip(usize, u8),
    Set(usize, u8),
    Truncate(usize),
    Insert(usize, u8),
    Word(usize, u64),
    DupEntry(usize),
    SwapEntries(usize, usize),
    /// writes a whole 128-bit label (low, high) into entry k (F2 needed a label-0 leaf at D = 127)
    Label(usize, u64, u64),
}

#[derive(Clone, Debug, PartialEq)]
struct Mutation {
    case: Case,
    blob_ops: Vec<BlobOp>,
    struct_edit: &'static str,
}

/// struct_update edits of a valid histogram `h` (SQL); some make it invalid, some keep it valid.
const STRUCT_EDITS: &[&str] = &[
    "n := h.n + 1",
    "n := 0",
    "n := -1",
    "n_skipped := -5",
    "dim := 0",
    "dim := h.dim + 1",
    "max_depth := 128",
    "max_depth := -1",
    "max_depth := 0",
    "max_depth := h.max_depth + 1",
    "lo := h.hi",
    "hi := h.lo",
    "lo := []::DOUBLE[]",
    "lo := list_transform(h.lo, lambda v: 'nan'::DOUBLE)",
    "hi := list_transform(h.hi, lambda v: 'inf'::DOUBLE)",
    "priority := 'zzz'",
    "priority := 'SPC'",
    "threshold := 'nan'::DOUBLE",
    "threshold := -1.0",
    "cells := list_reverse(h.cells)",
    "cells := []",
    "cells := h.cells[2:]",
    "cells := h.cells || h.cells",
    "cells := list_transform(h.cells, lambda e: {'label': e.label + 1, 'count': e.count})",
    "cells := list_transform(h.cells, lambda e: {'label': e.label, 'count': 0})",
    "cells := list_transform(h.cells, lambda e: {'label': 0::UHUGEINT, 'count': e.count})",
    "cells := list_transform(h.cells, lambda e: {'label': e.label, 'count': 9223372036854775807})",
    "leaves := list_reverse(h.leaves)",
    "leaves := []",
    "leaves := h.leaves || h.leaves",
    "leaves := [{'label': 1::UHUGEINT, 'depth': 0, 'count': h.n, 'volume': 1.0, 'density': 1.0}]",
    "leaves := [{'label': 1::UHUGEINT, 'depth': 0, 'count': h.n, 'volume': 1.0, 'density': 1.0}] || h.leaves",
    "leaves := list_transform(h.leaves, lambda e: {'label': e.label * 2, 'depth': e.depth, 'count': e.count, 'volume': e.volume, 'density': e.density})",
    "leaves := list_transform(h.leaves, lambda e: {'label': e.label, 'depth': e.depth, 'count': e.count + 1, 'volume': e.volume, 'density': e.density})",
    "leaves := list_transform(h.leaves, lambda e: {'label': e.label, 'depth': 99, 'count': e.count, 'volume': -1.0, 'density': 'nan'::DOUBLE})",
];

fn blob_op(g: &mut Source) -> BlobOp {
    let at = g.int(0usize..=400);
    match g.int(0u32..=10) {
        0..=2 => BlobOp::Flip(at, 1u8 << g.int(0u32..=7)),
        3 => BlobOp::Set(at, *g.pick(&[0u8, 1, 0x7f, 0x80, 0xff])),
        4 => BlobOp::Truncate(at),
        5 => BlobOp::Insert(at, g.int(0u8..=255)),
        6..=7 => BlobOp::Word(
            8 * g.int(3usize..=40),
            *g.pick(&[0u64, 1, 2, u64::MAX, 1 << 63, (1 << 63) - 1, 127, 128, 1u64 << 32]),
        ),
        8 => BlobOp::DupEntry(g.int(0usize..=10)),
        9 => {
            let (lo, hi) = *g.pick(&[(0u64, 0u64), (1, 0), (0, 1u64 << 63), (u64::MAX, u64::MAX), (2, 0), (0, 1)]);
            BlobOp::Label(g.int(0usize..=10), lo, hi)
        },
        _ => BlobOp::SwapEntries(g.int(0usize..=10), g.int(0usize..=10)),
    }
}

fn mutations() -> impl Gen<Value = Mutation> {
    (|g: &mut Source| Mutation {
        case: case(g, 30),
        blob_ops: (0..g.int(1usize..=3)).map(|_| blob_op(g)).collect(),
        struct_edit: STRUCT_EDITS[g.index(STRUCT_EDITS.len())],
    })
    .with_shrink(|m: &Mutation, visit| {
        if m.blob_ops.len() > 1 {
            for i in 0..m.blob_ops.len() {
                let mut ops = m.blob_ops.clone();
                ops.remove(i);
                visit(Mutation { blob_ops: ops, ..m.clone() })?;
            }
        }
        shrink_case(&m.case, &mut |c| visit(Mutation { case: c, ..m.clone() }))
    })
}

fn apply(bytes: &[u8], ops: &[BlobOp]) -> Vec<u8> {
    let mut b = bytes.to_vec();
    // entries are 24 bytes, after the header (40 + 16 d) and the cell count (8): approximate offsets are fine
    for op in ops {
        let len = b.len();
        match *op {
            BlobOp::Flip(i, m) if len > 0 => b[i % len] ^= m,
            BlobOp::Set(i, v) if len > 0 => b[i % len] = v,
            BlobOp::Truncate(i) => b.truncate(i % (len + 1)),
            BlobOp::Insert(i, v) => b.insert(i % (len + 1), v),
            BlobOp::Word(i, w) if i + 8 <= len => b[i..i + 8].copy_from_slice(&w.to_le_bytes()),
            BlobOp::DupEntry(k) => {
                let s = 64 + 24 * k;
                if s + 24 <= len {
                    let e = b[s..s + 24].to_vec();
                    b.splice(s..s, e);
                }
            },
            BlobOp::SwapEntries(x, y) => {
                let (sx, sy) = (64 + 24 * x, 64 + 24 * y);
                if sx.max(sy) + 24 <= len && sx != sy {
                    for j in 0..24 {
                        b.swap(sx + j, sy + j);
                    }
                }
            },
            BlobOp::Label(k, lo, hi) => {
                let s = 64 + 24 * k;
                if s + 16 <= len {
                    b[s..s + 8].copy_from_slice(&lo.to_le_bytes());
                    b[s + 8..s + 16].copy_from_slice(&hi.to_le_bytes());
                }
            },
            _ => {},
        }
    }
    b
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02X}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

/// Errors other than Invalid Input on a malformed histogram (a binder or conversion error is fine too: it is
/// the SQL around the mutation that DuckDB refused).
fn wrong_errors(out: &Out) -> Vec<(String, String)> {
    out.sections
        .iter()
        .flat_map(|s| s.errs.iter().cloned())
        .filter(|(ty, _)| !matches!(ty.as_str(), "Invalid Input" | "Binder" | "Conversion" | "Out of Range"))
        .collect()
}

/// For a histogram expression the function accepted: its leaves' counts sum to n and densities integrate to 1.
fn consistency(s: &mut Script, h: &str) -> usize {
    s.section(&format!(
        "SELECT (SELECT ({h}).n) AS n, sum(count)::BIGINT AS total, sum(density * volume) AS integral FROM rp_leaves(({h}))"
    ))
}

fn check_consistent(out: &Out, sec: usize, what: &str, m: &Mutation) {
    let s = &out.sections[sec];
    if !s.errs.is_empty() || s.rows.is_empty() {
        return; // refused: fine
    }
    let row: serde_json::Value = serde_json::from_str(&s.rows[0]).unwrap();
    let (n, total, integral) = (row["n"].as_u64(), row["total"].as_u64(), row["integral"].as_f64());
    if n.is_none() {
        return; // a NULL histogram
    }
    let ok = total == n && integral.map_or(false, |v| (v - 1.0).abs() < 1e-9);
    if !ok {
        fail(&format!("p3:inconsistent:{what}"), &format!("{row}\n{m:#?}"));
    }
}

fn check(m: &Mutation) -> ephyra::TestResult {
    let c = &m.case;
    let has_points = c.rows.iter().any(|r| {
        r.as_ref().is_some_and(|cs| {
            let x: Option<Vec<f64>> = cs.iter().map(|v| if let rp_ephyra::gen::Coord::V(x) = v { Some(*x) } else { None }).collect();
            x.is_some_and(|x| model::cell(&x, &c.lo, &c.hi, c.depth).is_some())
        })
    });
    ephyra::assume!(has_points);

    // 1. the valid histogram's blob
    let mut s = Script::new();
    s.stmt(&c.table_sql());
    let sb = s.section(&format!("SELECT hex(rp_to_blob(rp_histogram(x, {}))) AS b FROM pts", c.args()));
    let out = s.run();
    check_crash(&out);
    let blob = unhex(out.sections[sb].row()["b"].as_str().unwrap());
    let bad = hex(&apply(&blob, &m.blob_ops));

    // 2. the mutated blob and the mutated STRUCT through every function
    let mut s = Script::new();
    s.stmt(&c.table_sql());
    s.stmt(&format!("CREATE TABLE h AS SELECT rp_histogram(x, {}) AS h FROM pts", c.args()));
    s.stmt(&format!("CREATE TABLE bad AS SELECT unhex('{bad}') AS b"));
    s.stmt(&format!("CREATE TABLE sbad AS SELECT struct_update(h, {}) AS h FROM h", m.struct_edit));
    let blob_h = "SELECT rp_from_blob(b) FROM bad";
    let struct_h = "SELECT h FROM sbad";
    let mut secs = vec![];
    for (what, h) in [("blob", blob_h), ("struct", struct_h)] {
        secs.push((what, "consistency", consistency(&mut s, h)));
        s.section(&format!("SELECT rp_density(({h}), x) FROM pts"));
        s.section(&format!("SELECT count(*) FROM rp_coarsening_path(({h}))"));
        s.section(&format!("SELECT (rp_select(({h}))).n"));
        s.section(&format!("SELECT rp_l1_distance(({h}), (SELECT h FROM h))"));
        s.section(&format!("SELECT count(*) FROM rp_l1_parts(({h}), (SELECT h FROM h), at := 'coarser')"));
        secs.push((what, "select", consistency(&mut s, &format!("SELECT rp_select(({h}))"))));
        secs.push((what, "roundtrip", consistency(&mut s, &format!("SELECT rp_from_blob(rp_to_blob(({h})))"))));
    }
    s.section(&format!("SELECT rp_merge_states((SELECT rp_to_blob(h) FROM h), (SELECT b FROM bad))"));
    s.section(&format!("SELECT rp_merge_states((SELECT b FROM bad), (SELECT b FROM bad))"));
    let out = s.run();
    check_crash(&out);
    // setup first: a mutation DuckDB's own SQL refuses (e.g. e.label * 2 overflowing UHUGEINT at D = 127) never
    // reaches rp, and every later section then misses its table; such a case does not apply
    if !out.pre.errs.is_empty() {
        if out.pre.errs.iter().all(|(ty, _)| matches!(ty.as_str(), "Out of Range" | "Conversion" | "Binder")) {
            return ephyra::TestResult::Discard("the SQL mutation itself was refused".into());
        }
        fail("p3:setup", &format!("{:?}\n{}", out.pre.errs, out.script));
    }
    let wrong = wrong_errors(&out);
    if !wrong.is_empty() {
        fail(&format!("p3:error_type:{}", rp_ephyra::driver::words(&wrong[0].0, 3)), &format!("{wrong:?}\n{m:#?}"));
    }
    ephyra::cover(out.sections[secs[3].2].errs.is_empty(), "mutated STRUCT accepted");
    for (what, kind, sec) in secs {
        check_consistent(&out, sec, &format!("{what}_{kind}"), m);
    }
    ephyra::TestResult::Pass
}

#[ephyra::test(gen = mutations(), tests = 300)]
fn p3_malformed(m: Mutation) -> ephyra::TestResult {
    check(&m)
}
