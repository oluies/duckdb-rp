//! P0 + P2 (NOTES.md): one histogram, five ways. The blob of the aggregate on 1 thread = on 4 threads =
//! rp_histogram_stream's = the blobs of a random partition merged with rp_merge_states in a random order =
//! rp_to_blob(rp_from_blob(blob)).
//!
//! README: "the result is the same on any number of threads", "Histograms of separate data sets merge exactly";
//! docs, functions: rp_histogram_stream gives "the same histogram"; FORMAT.md: "round-trips exactly".
use ephyra::prelude::*;
use rp_ephyra::driver::{check_crash, fail, Script};
use rp_ephyra::gen::{case, shrink_case, Case};

#[derive(Clone, Debug, PartialEq)]
struct Split {
    case: Case,
    parts: u32,
    mult: u32,
    order_desc: bool,
}

fn splits() -> impl Gen<Value = Split> {
    (|g: &mut Source| Split {
        case: case(g, 120),
        parts: g.int(1u32..=5),
        mult: *g.pick(&[1u32, 7, 13]),
        order_desc: g.bool(),
    })
    .with_shrink(|s: &Split, visit| shrink_case(&s.case, &mut |c| visit(Split { case: c, ..s.clone() })))
}

fn check(s: &Split) {
    let c = &s.case;
    let mut sc = Script::new();
    sc.stmt(&c.table_sql());
    let args = c.args();
    let hist = |src: &str| format!("rp_to_blob(rp_histogram(x, {args})) AS b FROM {src}");
    let s1 = sc.section(&format!("SET threads = 1; CREATE TABLE b1 AS SELECT {}", hist("pts")));
    let s4 = sc.section(&format!("SET threads = 4; CREATE TABLE b4 AS SELECT {}", hist("pts")));
    let ss = sc.section(&format!("CREATE TABLE bs AS SELECT rp_to_blob(h) AS b FROM rp_histogram_stream('SELECT x FROM pts', {args})"));
    let sm = sc.section(&format!(
        "CREATE TABLE bm AS SELECT list_reduce(list(b ORDER BY k {}), lambda a, b: rp_merge_states(a, b)) AS b \
         FROM (SELECT (i * {}) % {} AS k, rp_to_blob(rp_histogram(x, {args})) AS b FROM pts GROUP BY k)",
        if s.order_desc { "DESC" } else { "" },
        s.mult,
        s.parts
    ));
    let cmp = sc.section(
        "SELECT (SELECT * FROM b1) IS NOT DISTINCT FROM (SELECT * FROM b4) AS threads, \
                (SELECT * FROM b1) IS NOT DISTINCT FROM (SELECT b FROM bs) AS stream, \
                (SELECT * FROM b1) IS NOT DISTINCT FROM (SELECT b FROM bm) AS merged, \
                (SELECT * FROM b1) IS NOT DISTINCT FROM (SELECT rp_to_blob(rp_from_blob(b)) FROM (SELECT * FROM b1) t(b)) AS roundtrip",
    );
    let out = sc.run();
    check_crash(&out);
    for (i, what) in [(s1, "threads1"), (s4, "threads4"), (ss, "stream"), (sm, "merge")] {
        if !out.sections[i].errs.is_empty() {
            fail(&format!("p2:error:{what}"), &format!("{:?}\n{s:#?}", out.sections[i].errs));
        }
    }
    let row = out.sections[cmp].row();
    ephyra::cover(c.rows.iter().any(|r| r.is_some()), "rows present");
    ephyra::cover(s.parts > 1, "several parts merged");
    for key in ["threads", "stream", "merged", "roundtrip"] {
        if row[key] != serde_json::Value::Bool(true) {
            fail(&format!("p2:{key}"), &format!("{row}\n{s:#?}"));
        }
    }
}

#[ephyra::test(gen = splits(), tests = 300)]
fn p2_paths(s: Split) {
    check(&s);
}
