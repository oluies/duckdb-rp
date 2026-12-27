//! P8 (rp's NOTES.md, Section 16): rp_l1_distance at the finer and the coarser leaf equals the model (src/model.rs,
//! l1) on two histograms of one box with their own D, priority, threshold and points; it is symmetric, the
//! contributions of rp_l1_parts add up to it, the coarser is at most the finer, and it is NULL when either
//! histogram has no density (NULL, or n = 0). Source of the expectations: NOTES.md Section 16 and the docs'
//! functions page.
use rp_ephyra::driver::{check_crash, fail, Script, Section};
use rp_ephyra::gen::{pairs, Case};
use rp_ephyra::{close, model};
use serde_json::Value;

fn rows(s: &Section, what: &str, p: &(Case, Case)) -> Vec<Value> {
    if !s.errs.is_empty() {
        fail(&format!("p8:error:{what}"), &format!("{:?}\n{p:#?}", s.errs));
    }
    s.rows.iter().map(|r| serde_json::from_str(r).expect("a JSON row")).collect()
}

fn leaves(s: &Section, what: &str, p: &(Case, Case)) -> Vec<(u128, u64)> {
    rows(s, what, p)
        .iter()
        .map(|r| (r["label"].as_str().expect("a label").parse().expect("a label"), r["count"].as_u64().expect("a count")))
        .collect()
}

fn check(p: &(Case, Case)) {
    let (a, b) = p;
    let mut s = Script::new();
    s.stmt(&a.table_sql());
    s.stmt(&b.table_sql().replacen("CREATE TABLE pts ", "CREATE TABLE pts_b ", 1));
    s.stmt(&format!("CREATE TABLE ha AS SELECT rp_histogram(x, {}) AS h FROM pts", a.args()));
    s.stmt(&format!("CREATE TABLE hb AS SELECT rp_histogram(x, {}) AS h FROM pts_b", b.args()));
    let s_la = s.section("SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT h FROM ha))");
    let s_lb = s.section("SELECT label::VARCHAR AS label, count FROM rp_leaves((SELECT h FROM hb))");
    let s_n = s.section("SELECT (SELECT h.n FROM ha) AS na, (SELECT h.n FROM hb) AS nb");
    let s_d = s.section(
        "SELECT rp_l1_distance(ha.h, hb.h) AS finer, rp_l1_distance(ha.h, hb.h, at := 'coarser') AS coarser, \
         rp_l1_distance(hb.h, ha.h) AS back FROM ha, hb",
    );
    let s_parts = s.section(
        "SELECT (SELECT sum(contribution) FROM rp_l1_parts((SELECT h FROM ha), (SELECT h FROM hb))) AS finer, \
         (SELECT sum(contribution) FROM rp_l1_parts((SELECT h FROM ha), (SELECT h FROM hb), at := 'coarser')) AS coarser",
    );
    let out = s.run();
    check_crash(&out);
    if !out.pre.errs.is_empty() {
        fail("p8:setup", &format!("{:?}\n{}", out.pre.errs, out.script));
    }
    let sec = |i: usize| &out.sections[i];
    let (la, lb) = (leaves(sec(s_la), "leaves_a", p), leaves(sec(s_lb), "leaves_b", p));
    let n = rows(sec(s_n), "n", p);
    let (na, nb) = (n[0]["na"].as_u64().unwrap_or(0), n[0]["nb"].as_u64().unwrap_or(0));
    let d = &rows(sec(s_d), "distance", p)[0];
    let parts = &rows(sec(s_parts), "parts", p)[0];
    if na == 0 || nb == 0 {
        if !(d["finer"].is_null() && d["coarser"].is_null() && parts["finer"].is_null()) {
            fail("p8:not_null", &format!("got {d} and {parts} with n = {na}, {nb}\n{p:#?}"));
        }
        return;
    }
    ephyra::cover(la.len() > 1 && lb.len() > 1, "both histograms with more than one leaf");
    ephyra::cover(a.depth != b.depth, "different D");
    for (at, finer) in [("finer", true), ("coarser", false)] {
        let want = model::l1(&la, na, &lb, nb, finer);
        let got = d[at].as_f64().expect("a distance");
        if !close(got, want, 1e-12, 1e-15) {
            fail(&format!("p8:{at}"), &format!("got {got}, want {want}\na {la:?} n {na}\nb {lb:?} n {nb}\n{p:#?}"));
        }
        if !close(parts[at].as_f64().expect("a sum"), got, 1e-12, 1e-15) {
            fail(&format!("p8:parts_{at}"), &format!("parts {} against {got}\n{p:#?}", parts[at]));
        }
    }
    let (finer, coarser, back) = (d["finer"].as_f64().unwrap(), d["coarser"].as_f64().unwrap(), d["back"].as_f64().unwrap());
    if !close(finer, back, 1e-12, 1e-15) || coarser > finer + 1e-12 || !(0.0..=2.0 + 1e-12).contains(&finer) {
        fail("p8:shape", &format!("finer {finer}, back {back}, coarser {coarser}\n{p:#?}"));
    }
}

#[ephyra::test(gen = pairs(30), tests = 300)]
fn p8_l1(p: (Case, Case)) {
    check(&p);
}
