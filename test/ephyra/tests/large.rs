//! P4, P5, P6 (NOTES.md, third round): large cases whose points are generated in SQL, so that several thread
//! states form and the dense, flat, Absorb and parallel-merge paths of rp_histogram are reached.
//!
//! P4: the blob of rp_histogram on 1 thread = on T threads = rp_histogram_stream = the GROUP BY groups' blobs merged
//!     with rp_merge_states (ascending and descending); per group, 1 thread = T. README: "the result is the same on
//!     any number of threads", "Histograms of separate data sets merge exactly"; docs functions: rp_histogram_stream
//!     gives "the same histogram", rp_merge_states "merges two blobs exactly ... A NULL side counts as empty";
//!     NOTES.md Section 13: "byte for byte".
//! P5: with SET rp_max_cells = M, rp_histogram fails ("more than rp_max_cells = M") exactly when it has more than M
//!     distinct cells. Docs functions, Settings: "a rp_histogram state holding more than N distinct cells fails".
//! P6: rp_density(h, x) = the density of the leaf over rp_cell(x, lo, hi, D), 0 if none or outside the box, NULL for
//!     a NULL or NaN coordinate (an infinite one is outside the box); the same with the cells emptied. Docs functions: rp_density "is 0 in empty regions and
//!     outside the box, and NULL for a NaN or NULL coordinate"; rp_density reads no cells (#22).
use ephyra::prelude::*;
use rp_ephyra::driver::{check_crash, fail, Out, Script, Section};
use rp_ephyra::{close, model};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Dist {
    Uniform,
    /// floor(u * 2^q) / 2^q: dyadic points, exactly on split midpoints of a dyadic box
    Grid(u32),
    /// u^p: points piled up near lo
    Power(f64),
    /// the point of row i % m: many duplicates, counts above the threshold
    Dup(u64),
}

#[derive(Clone, Debug, PartialEq)]
struct Large {
    seed: u64,
    lo: Vec<f64>,
    hi: Vec<f64>,
    depth: u32,
    rows: u64,
    dist: Dist,
    specials: bool,
    threads: u32,
    groups: u32,
    spc: bool,
    threshold: Option<f64>,
    max_cells: bool,
    tau: f64,
}

const BOXES: &[(f64, f64)] = &[(0.0, 1.0), (-1.0, 3.0), (-1e6, 0.0), (0.25, 3.25), (0.0, 1024.0), (-8.0, 8.0)];
const ROWS: &[u64] = &[1_000, 20_000, 150_000, 300_000, 1_100_000, 2_500_000];

fn large() -> impl Gen<Value = Large> {
    (|g: &mut Source| {
        let d = *g.pick(&[1usize, 2, 2, 3, 5, 10]);
        let (lo, hi): (Vec<f64>, Vec<f64>) = (0..d).map(|_| *g.pick(BOXES)).unzip();
        let depth = match g.weighted(&[(3, 0u8), (3, 1), (4, 2), (1, 3)]) {
            0 => g.int(1u32..=12),
            1 => g.int(13u32..=26),
            2 => g.int(27u32..=63),
            _ => g.int(64u32..=127),
        };
        let dist = match g.int(0u8..=3) {
            0 => Dist::Uniform,
            1 => Dist::Grid(g.int(1u32..=20)),
            2 => Dist::Power(*g.pick(&[2.0, 4.0, 8.0])),
            _ => Dist::Dup(*g.pick(&[7u64, 1000, 50_000])),
        };
        let spc = g.bool_with(0.25);
        let threshold = if g.bool_with(0.4) {
            None
        } else if spc {
            Some(*g.pick(&[0.0, 0.01, 0.2]))
        } else {
            Some(*g.pick(&[0.0, 3.0, 50.0, 1000.0]))
        };
        if g.bool_with(0.15) {
            // the parallel merge: flat depths, several row groups and over 2^20 distinct cells (NOTES.md, reach)
            let d = *g.pick(&[2usize, 3, 5]);
            let (lo, hi): (Vec<f64>, Vec<f64>) = (0..d).map(|_| *g.pick(BOXES)).unzip();
            return Large {
                seed: g.int(1u64..=60_000),
                lo,
                hi,
                depth: g.int(40u32..=63),
                rows: *g.pick(&[ROWS[4], ROWS[5]]),
                dist: Dist::Uniform,
                specials: g.bool(),
                threads: *g.pick(&[4u32, 8, 18]),
                groups: *g.pick(&[1u32, 3]),
                spc: false,
                threshold: Some(*g.pick(&[50.0, 1000.0])),
                max_cells: g.bool_with(0.5),
                tau: 1.0,
            };
        }
        Large {
            seed: g.int(1u64..=60_000), // shifted 48 bits into a UBIGINT: must stay below 2^16
            lo,
            hi,
            depth,
            rows: *g.weighted(&[(1, ROWS[0]), (2, ROWS[1]), (3, ROWS[2]), (3, ROWS[3]), (2, ROWS[4]), (1, ROWS[5])]),
            dist,
            specials: g.bool_with(0.6),
            threads: *g.pick(&[2u32, 4, 8, 18]),
            groups: *g.pick(&[1u32, 3, 7]),
            spc,
            threshold,
            max_cells: g.bool_with(0.4),
            tau: 1.0,
        }
    })
    .with_shrink(|c: &Large, visit| {
        let i = ROWS.iter().position(|&r| r == c.rows).unwrap_or(0);
        if i > 0 {
            visit(Large { rows: ROWS[i - 1], ..c.clone() })?;
        }
        if c.lo.len() > 1 {
            visit(Large { lo: c.lo[..1].to_vec(), hi: c.hi[..1].to_vec(), ..c.clone() })?;
        }
        for (field, v) in [(c.threads != 2, Large { threads: 2, ..c.clone() }),
                           (c.groups != 1, Large { groups: 1, ..c.clone() }),
                           (c.specials, Large { specials: false, ..c.clone() }),
                           (c.dist != Dist::Uniform, Large { dist: Dist::Uniform, ..c.clone() }),
                           (c.threshold.is_some(), Large { threshold: None, ..c.clone() }),
                           (c.max_cells, Large { max_cells: false, ..c.clone() })] {
            if field {
                visit(v)?;
            }
        }
        if c.depth > 1 {
            visit(Large { depth: c.depth / 2, ..c.clone() })?;
        }
        std::ops::ControlFlow::Continue(())
    })
}

fn lit(v: &[f64]) -> String {
    format!("[{}]::DOUBLE[]", v.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>().join(", "))
}

impl Large {
    fn args(&self) -> String {
        let mut a = format!("{}, {}, {}, priority := '{}'", lit(&self.lo), lit(&self.hi), self.depth,
                            if self.spc { "spc" } else { "seb" });
        if let Some(t) = self.threshold {
            a += &format!(", threshold := {t:?}");
        }
        a
    }
    /// The points table, generated in SQL from (seed, row, coordinate).
    fn table_sql(&self) -> String {
        let row = match self.dist {
            Dist::Dup(m) => format!("(i % {m})"),
            _ => "i".to_string(),
        };
        let coords: Vec<String> = (0..self.lo.len())
            .map(|j| {
                let u = format!("((hash(({}::UBIGINT << 48) | ({row}::UBIGINT << 10) | {j}::UBIGINT) >> 11)::DOUBLE \
                                 * 1.1102230246251565e-16)", self.seed);
                let v = match self.dist {
                    Dist::Grid(q) => format!("(floor({u} * {}) / {})", 1u64 << q, 1u64 << q),
                    Dist::Power(p) => format!("pow({u}, {p:?})"),
                    _ => u,
                };
                let (lo, hi) = (self.lo[j], self.hi[j]);
                let x = format!("({lo:?} + {v} * ({:?}))", hi - lo);
                if self.specials && j == 0 {
                    format!("CASE WHEN i % 59 = 0 THEN NULL WHEN i % 67 = 0 THEN 'nan'::DOUBLE \
                             WHEN i % 71 = 0 THEN 'inf'::DOUBLE WHEN i % 73 = 0 THEN '-inf'::DOUBLE \
                             WHEN i % 41 = 0 THEN {:?} WHEN i % 31 = 0 THEN {hi:?} ELSE {x} END", hi + (hi - lo))
                } else {
                    x
                }
            })
            .collect();
        let point = format!("[{}]::DOUBLE[]", coords.join(", "));
        let point = if self.specials { format!("CASE WHEN i % 53 = 0 THEN NULL ELSE {point} END") } else { point };
        format!("CREATE TABLE pts AS SELECT i, {point} AS x FROM range({}) t(i)", self.rows)
    }
}

fn errors(out: &Out, i: usize, what: &str, c: &Large) {
    if !out.sections[i].errs.is_empty() {
        fail(&format!("p4:error:{what}"), &format!("{:?}\n{c:#?}\n{}", out.sections[i].errs, c.table_sql()));
    }
}

fn check(c: &Large) {
    std::env::set_var("EPH_TIMEOUT_S", "240");
    let args = c.args();
    let t = c.threads;
    let mut sc = Script::new();
    sc.stmt("SET threads = 8").stmt(&c.table_sql());
    let agg = |threads: u32, table: &str| {
        format!("SET threads = {threads}; CREATE TABLE {table} AS SELECT rp_to_blob(rp_histogram(x, {args})) AS b FROM pts")
    };
    let grouped = |threads: u32, table: &str| {
        format!("SET threads = {threads}; CREATE TABLE {table} AS SELECT i % {} AS g, \
                 rp_to_blob(rp_histogram(x, {args})) AS b FROM pts GROUP BY g", c.groups)
    };
    let s1 = sc.section(&agg(1, "b1"));
    let st = sc.section(&agg(t, "bt"));
    let ss = sc.section(&format!("SET threads = {t}; CREATE TABLE bs AS SELECT rp_to_blob(h) AS b FROM \
                                  rp_histogram_stream('SELECT x FROM pts', {args})"));
    let sg1 = sc.section(&grouped(1, "g1"));
    let sgt = sc.section(&grouped(t, "gt"));
    let cmp = sc.section(
        "SELECT (SELECT b FROM b1) IS NOT DISTINCT FROM (SELECT b FROM bt) AS threads, \
                (SELECT b FROM b1) IS NOT DISTINCT FROM (SELECT b FROM bs) AS stream, \
                (SELECT count(*) FROM g1 FULL JOIN gt USING (g) WHERE g1.b IS DISTINCT FROM gt.b)::BIGINT AS grouped_diff, \
                (SELECT b FROM b1) IS NOT DISTINCT FROM \
                  (SELECT list_reduce(list(b ORDER BY g), lambda a, b: rp_merge_states(a, b)) FROM g1) AS merged, \
                (SELECT b FROM b1) IS NOT DISTINCT FROM \
                  (SELECT list_reduce(list(b ORDER BY g DESC), lambda a, b: rp_merge_states(a, b)) FROM g1) AS merged_desc, \
                (SELECT len(rp_from_blob(b).cells) FROM b1)::BIGINT AS cells",
    );
    // P6: rp_density against a lookup of the leaf over rp_cell, on a sample of the points and the box's edges
    let (lo, hi, d) = (lit(&c.lo), lit(&c.hi), c.depth);
    let step = (c.rows / 400).max(1);
    let dens = sc.section(&format!(
        "WITH h AS (SELECT rp_from_blob(b) AS h FROM b1), \
         s AS (SELECT row_number() OVER () AS id, x FROM (SELECT x FROM pts WHERE i % {step} = 0 \
               UNION ALL SELECT {lo} UNION ALL SELECT {hi})), \
         lv AS (SELECT label, density FROM rp_leaves((SELECT h FROM h))), \
         c AS (SELECT id, x, rp_cell(x, {lo}, {hi}, {d}) AS cell FROM s), \
         hit AS (SELECT id, max(lv.density) AS density FROM (SELECT id, cell, unnest(range(0, {d} + 1)) AS k FROM c \
                 WHERE cell IS NOT NULL) q JOIN lv ON lv.label = q.cell >> q.k::UHUGEINT GROUP BY id), \
         r AS (SELECT c.id, \
                 CASE WHEN c.x IS NULL OR len(list_filter(c.x, lambda v: v IS NULL OR isnan(v))) > 0 THEN NULL \
                      WHEN c.cell IS NULL THEN 0.0 ELSE coalesce(hit.density, 0.0) END AS want, \
                 rp_density((SELECT h FROM h), c.x) AS got, \
                 rp_density(struct_update((SELECT h FROM h), cells := []::STRUCT(label UHUGEINT, count BIGINT)[]), c.x) AS tree_only \
               FROM c LEFT JOIN hit USING (id)) \
         SELECT count(*)::BIGINT AS n, \
                count(*) FILTER (WHERE NOT (got IS NOT DISTINCT FROM want OR abs(got - want) <= 1e-12 * abs(want)))::BIGINT AS bad, \
                count(*) FILTER (WHERE tree_only IS DISTINCT FROM got)::BIGINT AS bad_tree, \
                count(*) FILTER (WHERE want > 0)::BIGINT AS positive, \
                (SELECT list(struct_pack(x := c.x, got := got, want := want)) FROM r JOIN c USING (id) \
                 WHERE NOT (got IS NOT DISTINCT FROM want OR abs(got - want) <= 1e-12 * abs(want)) LIMIT 1) AS sample \
         FROM r"));
    let out = sc.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() {
        fail("p4:setup", &format!("{:?}\n{c:#?}\n{}", out.pre.errs, c.table_sql()));
    }
    for (i, what) in [(s1, "threads1"), (st, "threadsT"), (ss, "stream"), (sg1, "grouped1"), (sgt, "groupedT"), (dens, "density")] {
        errors(&out, i, what, c);
    }
    let row = out.sections[cmp].row();
    let cells = row["cells"].as_u64().unwrap_or(0);
    let several = t > 1 && c.rows > 2 * 122_880;
    ephyra::cover(c.depth <= 26 && cells >= (1u64 << c.depth) / 8, "dense");
    ephyra::cover((27..=63).contains(&c.depth), "flat");
    ephyra::cover((27..=63).contains(&c.depth) && several, "flat, several thread states (Absorb)");
    ephyra::cover((27..=63).contains(&c.depth) && several && cells >= 1 << 20, "parallel merge");
    ephyra::cover(c.depth >= 64, "deep labels");
    ephyra::cover(c.groups > 1, "several parts merged");
    for key in ["threads", "stream", "merged", "merged_desc"] {
        if row[key] != serde_json::Value::Bool(true) {
            fail(&format!("p4:{key}"), &format!("{row}\n{c:#?}\n{}", c.table_sql()));
        }
    }
    if row["grouped_diff"].as_u64() != Some(0) {
        fail("p4:grouped", &format!("{row}\n{c:#?}\n{}", c.table_sql()));
    }
    let d = out.sections[dens].row();
    if d["bad"].as_u64() != Some(0) {
        fail("p6:density", &format!("{d}\n{c:#?}\n{}", c.table_sql()));
    }
    if d["bad_tree"].as_u64() != Some(0) {
        fail("p6:tree_only", &format!("{d}\n{c:#?}\n{}", c.table_sql()));
    }
    if c.max_cells && cells >= 2 {
        check_max_cells(c, cells);
    }
}

/// P5: rp_max_cells = cells - 1 must fail, rp_max_cells = cells must not.
fn check_max_cells(c: &Large, cells: u64) {
    let args = c.args();
    let mut sc = Script::new();
    sc.stmt("SET threads = 8").stmt(&c.table_sql());
    let sections: Vec<(u64, usize)> = [cells - 1, cells]
        .iter()
        .map(|&m| (m, sc.section(&format!("SET threads = {}; SET rp_max_cells = {m}; \
                                           SELECT len(rp_histogram(x, {args}).cells)::BIGINT AS c FROM pts", c.threads))))
        .collect();
    let out = sc.run();
    check_crash(&out);
    for (m, i) in sections {
        let s = &out.sections[i];
        let failed = s.errs.iter().any(|(_, msg)| msg.contains(&format!("more than rp_max_cells = {m}")));
        let other = s.errs.iter().any(|(_, msg)| !msg.contains("rp_max_cells"));
        if other {
            fail("p5:other_error", &format!("M = {m}, cells = {cells}: {:?}\n{c:#?}", s.errs));
        }
        if m < cells && !failed {
            fail("p5:missing_error", &format!("M = {m}, cells = {cells}: {:?}\n{c:#?}", s.rows));
        }
        if m >= cells && failed {
            fail("p5:unexpected_error", &format!("M = {m}, cells = {cells}: {:?}\n{c:#?}", s.errs));
        }
        if m >= cells && s.rows.first().map(|r| r.contains(&format!("{cells}"))) != Some(true) {
            fail("p5:count", &format!("M = {m}, cells = {cells}: {:?}\n{c:#?}", s.rows));
        }
    }
}

#[ephyra::test(gen = large(), tests = 120)]
fn p4_large(c: Large) {
    check(&c);
}

// ---------------------------------------------------------------------------------------------------------------
// P7 (NOTES.md, fourth round): rp_coarsening_path and rp_select on large histograms, against model::fast_path (the
// path's rules, checked against model::path in tests/model_self.rs). Docs functions: rp_coarsening_path "every
// state from the histogram (step 0) to the root. Each step merges the cherry of least priority. penalty = n_leaves /
// tau"; rp_select "the state on the path with the least loocv_score ('loocv'), or the greatest loglik - penalty
// ('penalised')"; NOTES.md Section 6 (ties: the earliest state).

fn path_cases() -> impl Gen<Value = Large> {
    (|g: &mut Source| {
        let mut c = large().generate(g);
        c.rows = *g.weighted(&[(2, ROWS[0]), (3, ROWS[1]), (3, ROWS[2]), (2, ROWS[3])]);
        c.threshold = if c.spc { Some(*g.pick(&[0.001, 0.01, 0.1])) } else { Some(*g.pick(&[3.0, 10.0, 50.0, 1000.0])) };
        if g.bool_with(0.3) {
            // many leaves: many uniform rows, a low threshold and a depth that lets the tree split (NOTES.md, reach)
            c.rows = *g.pick(&[ROWS[3], ROWS[4]]);
            c.dist = Dist::Uniform;
            c.depth = g.int(20u32..=40);
            c.spc = false;
            c.threshold = Some(3.0);
        }
        c.tau = *g.pick(&[0.25, 1.0, 4.0, 100.0]);
        c.groups = 1;
        c.max_cells = false;
        c
    })
    .with_shrink(|c: &Large, visit| {
        let i = ROWS.iter().position(|&r| r == c.rows).unwrap_or(0);
        if i > 0 {
            visit(Large { rows: ROWS[i - 1], ..c.clone() })?;
        }
        if c.lo.len() > 1 {
            visit(Large { lo: c.lo[..1].to_vec(), hi: c.hi[..1].to_vec(), ..c.clone() })?;
        }
        if c.specials {
            visit(Large { specials: false, ..c.clone() })?;
        }
        if c.dist != Dist::Uniform {
            visit(Large { dist: Dist::Uniform, ..c.clone() })?;
        }
        if c.depth > 1 {
            visit(Large { depth: c.depth / 2, ..c.clone() })?;
        }
        std::ops::ControlFlow::Continue(())
    })
}

fn json_rows(s: &Section, what: &str, c: &Large) -> Vec<serde_json::Value> {
    if !s.errs.is_empty() {
        fail(&format!("p7:error:{what}"), &format!("{:?}\n{c:#?}", s.errs));
    }
    s.rows.iter().map(|r| serde_json::from_str(r).expect("a JSON row")).collect()
}

fn pairs(rows: &[serde_json::Value]) -> Vec<(u128, u64)> {
    let mut v: Vec<(u128, u64)> = rows
        .iter()
        .map(|r| (r["label"].as_str().unwrap().parse().unwrap(), r["count"].as_u64().unwrap()))
        .collect();
    v.sort();
    v
}

fn check_path(c: &Large) {
    std::env::set_var("EPH_TIMEOUT_S", "240");
    let args = c.args();
    let tau = format!("{:?}", c.tau);
    let mut sc = Script::new();
    sc.stmt("SET threads = 8").stmt(&c.table_sql());
    let sh = sc.section(&format!("SET threads = {}; CREATE TABLE h AS SELECT rp_histogram(x, {args}) AS h FROM pts", c.threads));
    let s_n = sc.section("SELECT h.n AS n FROM h");
    let s_leaves = sc.section("SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT h FROM h))");
    let s_path = sc.section(&format!(
        "SELECT step, n_leaves, loglik, penalty, loocv_score FROM rp_coarsening_path((SELECT h FROM h), tau := {tau}) ORDER BY step"));
    let s_loo = sc.section("SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT rp_select(h) FROM h))");
    let s_pl = sc.section(&format!(
        "SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT rp_select(h, method := 'penalised', tau := {tau}) FROM h))"));
    let s_idem = sc.section(&format!(
        "SELECT rp_to_blob(rp_select(rp_select(h))) IS NOT DISTINCT FROM rp_to_blob(rp_select(h)) AS loocv, \
                rp_to_blob(rp_select(rp_select(h, method := 'penalised', tau := {tau}), method := 'penalised', tau := {tau})) \
                  IS NOT DISTINCT FROM rp_to_blob(rp_select(h, method := 'penalised', tau := {tau})) AS penalised FROM h"));
    let out = sc.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() {
        fail("p7:setup", &format!("{:?}\n{c:#?}\n{}", out.pre.errs, c.table_sql()));
    }
    json_rows(&out.sections[sh], "histogram", c);
    let n = json_rows(&out.sections[s_n], "n", c)[0]["n"].as_u64().unwrap_or(0);
    ephyra::cover(n > 0, "a non-empty histogram");
    if n == 0 {
        return;
    }
    let leaves = pairs(&json_rows(&out.sections[s_leaves], "leaves", c));
    let root = model::root_volume(&c.lo, &c.hi);
    let prio = if c.spc { model::Prio::Spc } else { model::Prio::Seb };
    let (want, merges) = model::fast_path(&leaves, n, root, prio);
    let got = json_rows(&out.sections[s_path], "path", c);
    ephyra::cover(leaves.len() >= 1000, "1,000 leaves or more");
    ephyra::cover(leaves.len() >= 100_000, "100,000 leaves or more");
    ephyra::cover(c.spc, "spc");
    if got.len() != want.len() {
        fail("p7:path_length", &format!("got {} steps, want {}\n{c:#?}", got.len(), want.len()));
    }
    let ll_scale = want.iter().map(|s| s.ll_mag).fold(1.0, f64::max);
    let loo_scale = want.iter().map(|s| s.loo_mag).fold(1.0, f64::max);
    for (k, (g, m)) in got.iter().zip(&want).enumerate() {
        let loo_ok = match (g["loocv_score"].as_f64(), m.loocv) {
            (None, None) => true,
            (Some(a), Some(b)) => close(a, b, 1e-9, 1e-12 * loo_scale),
            _ => false,
        };
        if g["n_leaves"].as_u64() != Some(m.n_leaves as u64)
            || !close(g["loglik"].as_f64().unwrap(), m.loglik, 1e-9, 1e-12 * ll_scale)
            || !close(g["penalty"].as_f64().unwrap(), m.n_leaves as f64 / c.tau, 1e-12, 0.0)
            || !loo_ok
        {
            fail("p7:path_step", &format!("step {k} of {}: got {g}\nwant {m:?}\n{c:#?}", want.len()));
        }
    }
    // rp_select: rp's chosen step is the earliest best by rp's own path; the model's score there must be the
    // model's best within the tolerance, and rp_select's leaves must be the model's leaves at that step
    for (sec, penalised) in [(s_loo, false), (s_pl, true)] {
        let score = |g: &serde_json::Value| {
            if penalised {
                g["loglik"].as_f64().map(|l| l - g["penalty"].as_f64().unwrap())
            } else {
                g["loocv_score"].as_f64().map(|j| -j)
            }
        };
        let best_rp = got.iter().filter_map(score).fold(f64::NEG_INFINITY, f64::max);
        let k = got.iter().position(|g| score(g) == Some(best_rp)).unwrap_or(0);
        let model_score = |s: &model::FastStep| if penalised { Some(s.loglik - s.n_leaves as f64 / c.tau) } else { s.loocv.map(|j| -j) };
        let best = want.iter().filter_map(model_score).fold(f64::NEG_INFINITY, f64::max);
        let scale = if penalised { ll_scale } else { loo_scale };
        let name = if penalised { "penalised" } else { "loocv" };
        if let Some(v) = model_score(&want[k]) {
            if !close(v, best, 1e-9, 1e-12 * scale) {
                fail(&format!("p7:select_score_{name}"), &format!("rp's step {k} scores {v}, the model's best is {best}\n{c:#?}"));
            }
        }
        let got_sel = pairs(&json_rows(&out.sections[sec], name, c));
        if got_sel != model::state_at(&leaves, &merges, k) {
            fail(&format!("p7:select_leaves_{name}"), &format!("step {k}: {} leaves, the model's state has {}\n{c:#?}",
                 got_sel.len(), model::state_at(&leaves, &merges, k).len()));
        }
    }
    let idem = json_rows(&out.sections[s_idem], "idempotent", c);
    for key in ["loocv", "penalised"] {
        if idem[0][key] != serde_json::Value::Bool(true) {
            fail(&format!("p7:idempotent_{key}"), &format!("{}\n{c:#?}", idem[0]));
        }
    }
}

#[ephyra::test(gen = path_cases(), tests = 100)]
fn p7_path_select(c: Large) {
    check_path(&c);
}
