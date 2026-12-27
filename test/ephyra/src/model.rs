//! An independent model of rp, written from NOTES.md (Sections 1-6, Decisions 1-4) and the docs page
//! "rp explained", not from the C++. Deliberately naive: clarity over speed.
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Prio {
    Seb,
    Spc,
}

impl Prio {
    pub fn sql(self) -> &'static str {
        match self {
            Prio::Seb => "seb",
            Prio::Spc => "spc",
        }
    }
}

/// The axis split at each depth: the first widest side, its width halved after each split.
pub fn split_order(lo: &[f64], hi: &[f64], depth: u32) -> Vec<usize> {
    let mut w: Vec<f64> = lo.iter().zip(hi).map(|(l, h)| h - l).collect();
    (0..depth)
        .map(|_| {
            let mut a = 0;
            for j in 1..w.len() {
                if w[a] < w[j] {
                    a = j; // strict: ties keep the lowest index
                }
            }
            w[a] /= 2.0;
            a
        })
        .collect()
}

/// The depth-`depth` label of x, or None if x is outside the closed root box or has a NaN coordinate.
pub fn cell(x: &[f64], lo: &[f64], hi: &[f64], depth: u32) -> Option<u128> {
    if x.iter().zip(lo.iter().zip(hi)).any(|(c, (l, h))| !(*c >= *l && *c <= *h)) {
        return None;
    }
    let (mut low, mut high, mut label) = (lo.to_vec(), hi.to_vec(), 1u128);
    for a in split_order(lo, hi, depth) {
        let mid = (low[a] + high[a]) / 2.0;
        let right = x[a] >= mid;
        if right {
            low[a] = mid;
        } else {
            high[a] = mid;
        }
        label = 2 * label + right as u128;
    }
    Some(label)
}

pub fn depth_of(label: u128) -> u32 {
    127 - label.leading_zeros()
}

pub fn root_volume(lo: &[f64], hi: &[f64]) -> f64 {
    lo.iter().zip(hi).map(|(l, h)| h - l).product()
}

pub fn volume(root: f64, label: u128) -> f64 {
    root * 0.5f64.powi(depth_of(label) as i32)
}

pub fn density(count: u64, n: u64, vol: f64) -> f64 {
    (count as f64 / n as f64) / vol
}

fn should_split(prio: Prio, t: f64, c: u64, n: u64, k: u32) -> bool {
    match prio {
        Prio::Seb => c as f64 > t,
        Prio::Spc => c > n - c || (1.0 - c as f64 / n as f64) * 0.5f64.powi(k as i32) > t,
    }
}

/// The threshold tree's leaves (label, count), left to right, from the depth-D cells.
pub fn build_leaves(cells: &BTreeMap<u128, u64>, depth: u32, prio: Prio, t: f64) -> Vec<(u128, u64)> {
    let n: u64 = cells.values().sum();
    fn go(node: u128, k: u32, members: &[(u128, u64)], depth: u32, n: u64, prio: Prio, t: f64, out: &mut Vec<(u128, u64)>) {
        let c: u64 = members.iter().map(|m| m.1).sum();
        if k == depth || !should_split(prio, t, c, n, k) {
            out.push((node, c));
            return;
        }
        let shift = depth - k - 1;
        let (l, r): (Vec<_>, Vec<_>) = members.iter().partition(|(lab, _)| (lab >> shift) & 1 == 0);
        if !l.is_empty() {
            go(2 * node, k + 1, &l, depth, n, prio, t, out);
        }
        if !r.is_empty() {
            go(2 * node + 1, k + 1, &r, depth, n, prio, t, out);
        }
    }
    let members: Vec<(u128, u64)> = cells.iter().map(|(a, b)| (*a, *b)).collect();
    let mut out = Vec::new();
    if !members.is_empty() {
        go(1, 0, &members, depth, n, prio, t, &mut out);
    }
    out
}

#[derive(Clone, Debug)]
pub struct Step {
    pub n_leaves: usize,
    pub loglik: f64,
    pub loocv: Option<f64>,
    /// Sums of the terms' magnitudes: an incremental sum (as rp keeps) is exact only to about
    /// epsilon times the largest terms it has carried, so tolerances scale with these.
    pub ll_mag: f64,
    pub loo_mag: f64,
    pub leaves: Vec<(u128, u64)>, // left to right
}

fn start(l: u128, depth: u32) -> u128 {
    l << (depth - depth_of(l))
}

fn magnitudes(leaves: &BTreeMap<u128, u64>, n: u64, root: f64) -> (f64, f64) {
    let nf = n as f64;
    leaves.iter().fold((0.0, 0.0), |(a, b), (l, c)| {
        let (c, v) = (*c as f64, volume(root, *l));
        (a + (c * (c.ln() - nf.ln() - v.ln())).abs(), b + (c / nf) * (c / nf) / v + 2.0 * (c / nf) * (c / nf) / v)
    })
}

fn scores(leaves: &BTreeMap<u128, u64>, n: u64, root: f64) -> (f64, Option<f64>) {
    let nf = n as f64;
    let ll = leaves.iter().map(|(l, c)| *c as f64 * ((*c as f64).ln() - nf.ln() - volume(root, *l).ln())).sum();
    let loo = (n >= 2).then(|| {
        leaves
            .iter()
            .map(|(l, c)| {
                let (c, v) = (*c as f64, volume(root, *l));
                let share = c / nf;
                share * share / v - 2.0 * share * ((c - 1.0) / (nf - 1.0)) / v
            })
            .sum()
    });
    (ll, loo)
}

fn under(p: u128, l: u128) -> bool {
    depth_of(l) >= depth_of(p) && l >> (depth_of(l) - depth_of(p)) == p
}

fn is_cherry(p: u128, leaves: &BTreeMap<u128, u64>) -> bool {
    !leaves.contains_key(&p)
        && [2 * p, 2 * p + 1].iter().all(|c| leaves.contains_key(c) || !leaves.keys().any(|l| under(*c, *l)))
}

fn priority(prio: Prio, c: u64, n: u64, k: u32) -> f64 {
    match prio {
        Prio::Seb => c as f64,
        Prio::Spc => (1.0 - c as f64 / n as f64) * 0.5f64.powi(k as i32),
    }
}

/// The coarsening path from `leaves` to the root: the cherry of least priority merged first, ties to the leftmost
/// (the least leftmost depth-D cell, then the smaller label, an ancestor before its descendant; NOTES.md Section 15).
pub fn path(leaves: &[(u128, u64)], n: u64, depth: u32, root: f64, prio: Prio) -> Vec<Step> {
    let mut cur: BTreeMap<u128, u64> = leaves.iter().cloned().collect();
    let snapshot = |cur: &BTreeMap<u128, u64>| {
        let (loglik, loocv) = scores(cur, n, root);
        let (ll_mag, loo_mag) = magnitudes(cur, n, root);
        let mut ls: Vec<(u128, u64)> = cur.iter().map(|(a, b)| (*a, *b)).collect();
        ls.sort_by_key(|(l, _)| start(*l, depth));
        Step { n_leaves: cur.len(), loglik, loocv, ll_mag, loo_mag, leaves: ls }
    };
    let mut out = vec![snapshot(&cur)];
    loop {
        let cherries: Vec<u128> = {
            let mut v: Vec<u128> = cur.keys().filter(|l| **l > 1).map(|l| l >> 1).filter(|p| is_cherry(*p, &cur)).collect();
            v.sort();
            v.dedup();
            v
        };
        if cherries.is_empty() {
            break;
        }
        let count = |p: u128, cur: &BTreeMap<u128, u64>| cur.get(&(2 * p)).copied().unwrap_or(0) + cur.get(&(2 * p + 1)).copied().unwrap_or(0);
        let p = *cherries
            .iter()
            .min_by(|a, b| {
                let (pa, pb) = (priority(prio, count(**a, &cur), n, depth_of(**a)), priority(prio, count(**b, &cur), n, depth_of(**b)));
                pa.partial_cmp(&pb).unwrap().then(start(**a, depth).cmp(&start(**b, depth))).then(a.cmp(b))
            })
            .unwrap();
        let c = count(p, &cur);
        cur.remove(&(2 * p));
        cur.remove(&(2 * p + 1));
        cur.insert(p, c);
        out.push(snapshot(&cur));
    }
    out
}

/// The score a selection method maximises (LOO is minimised: its negation), None when undefined.
pub fn score(s: &Step, penalised: bool, tau: f64) -> Option<f64> {
    if penalised {
        Some(s.loglik - s.n_leaves as f64 / tau)
    } else {
        s.loocv.map(|j| -j)
    }
}

/// A compensated (Neumaier) running sum: the model's own rounding stays far below the tolerances.
#[derive(Clone, Copy, Default, Debug)]
struct Sum {
    s: f64,
    c: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let t = self.s + x;
        self.c += if self.s.abs() >= x.abs() { (self.s - t) + x } else { (x - t) + self.s };
        self.s = t;
    }
    fn get(&self) -> f64 {
        self.s + self.c
    }
}

#[derive(Clone, Debug)]
pub struct FastStep {
    pub n_leaves: usize,
    pub loglik: f64,
    pub loocv: Option<f64>,
    pub ll_mag: f64,
    pub loo_mag: f64,
}

/// The coarsening path of `path`, for large leaf sets: the same rules (the cherry of least priority merged first,
/// ties to the leftmost; a node is a cherry when every leaf under it is one of its two children), with a heap of cherries,
/// a count of leaves under each node, and running sums of the score terms. Returns the steps and, for each step
/// after the first, the parent merged.
pub fn fast_path(leaves: &[(u128, u64)], n: u64, root: f64, prio: Prio) -> (Vec<FastStep>, Vec<u128>) {
    use std::cmp::Reverse;
    use std::collections::{BinaryHeap, HashMap};
    let nf = n as f64;
    let ll_term = |c: u64, l: u128| {
        let c = c as f64;
        c * (c.ln() - nf.ln() - volume(root, l).ln())
    };
    let loo_term = |c: u64, l: u128| {
        let (c, v) = (c as f64, volume(root, l));
        let share = c / nf;
        share * share / v - 2.0 * share * ((c - 1.0) / (nf - 1.0)) / v
    };
    let loo_mag_term = |c: u64, l: u128| {
        let (c, v) = (c as f64, volume(root, l));
        3.0 * (c / nf) * (c / nf) / v
    };
    let mut leaf: HashMap<u128, u64> = leaves.iter().cloned().collect();
    let mut under: HashMap<u128, u64> = HashMap::new();
    let (mut ll, mut loo, mut llm, mut loom) = (Sum::default(), Sum::default(), Sum::default(), Sum::default());
    for &(l, c) in leaves {
        let mut a = l;
        loop {
            *under.entry(a).or_insert(0) += 1;
            if a <= 1 {
                break;
            }
            a >>= 1;
        }
        ll.add(ll_term(c, l));
        llm.add(ll_term(c, l).abs());
        loo.add(loo_term(c, l));
        loom.add(loo_mag_term(c, l));
    }
    let is_cherry = |p: u128, leaf: &HashMap<u128, u64>, under: &HashMap<u128, u64>| {
        !leaf.contains_key(&p) && {
            let kids = leaf.contains_key(&(2 * p)) as u64 + leaf.contains_key(&(2 * p + 1)) as u64;
            kids >= 1 && under.get(&p).copied().unwrap_or(0) == kids
        }
    };
    let prio_of = |p: u128, leaf: &HashMap<u128, u64>| {
        let c = leaf.get(&(2 * p)).copied().unwrap_or(0) + leaf.get(&(2 * p + 1)).copied().unwrap_or(0);
        let x = match prio {
            Prio::Seb => c as f64,
            Prio::Spc => (1.0 - c as f64 / nf) * 0.5f64.powi(depth_of(p) as i32),
        };
        x.to_bits() // priorities are finite and >= 0, so their bits order like the numbers
    };
    // ties to the leftmost: the leftmost cell at the deepest leaf's depth orders like the one at depth D
    let deepest = leaves.iter().map(|(l, _)| depth_of(*l)).max().unwrap_or(0);
    let leftmost = |p: u128| p << (deepest - depth_of(p));
    let mut heap: BinaryHeap<Reverse<(u64, u128, u128)>> = BinaryHeap::new();
    let mut pushed: std::collections::HashSet<u128> = std::collections::HashSet::new();
    for &(l, _) in leaves {
        let p = l >> 1;
        if l > 1 && !pushed.contains(&p) && is_cherry(p, &leaf, &under) {
            pushed.insert(p);
            heap.push(Reverse((prio_of(p, &leaf), leftmost(p), p)));
        }
    }
    let snap = |count: usize, ll: &Sum, loo: &Sum, llm: &Sum, loom: &Sum| FastStep {
        n_leaves: count,
        loglik: ll.get(),
        loocv: (n >= 2).then(|| loo.get()),
        ll_mag: llm.get(),
        loo_mag: loom.get(),
    };
    let mut steps = vec![snap(leaf.len(), &ll, &loo, &llm, &loom)];
    let mut merges = Vec::new();
    while let Some(Reverse((_, _, p))) = heap.pop() {
        let mut c = 0u64;
        let mut k = 0u64;
        for ch in [2 * p, 2 * p + 1] {
            if let Some(cc) = leaf.remove(&ch) {
                ll.add(-ll_term(cc, ch));
                llm.add(-ll_term(cc, ch).abs());
                loo.add(-loo_term(cc, ch));
                loom.add(-loo_mag_term(cc, ch));
                c += cc;
                k += 1;
            }
        }
        leaf.insert(p, c);
        ll.add(ll_term(c, p));
        llm.add(ll_term(c, p).abs());
        loo.add(loo_term(c, p));
        loom.add(loo_mag_term(c, p));
        let mut a = p;
        loop {
            *under.get_mut(&a).expect("an ancestor of a leaf") -= k - 1;
            if a <= 1 {
                break;
            }
            a >>= 1;
        }
        merges.push(p);
        steps.push(snap(leaf.len(), &ll, &loo, &llm, &loom));
        let pp = p >> 1;
        if p > 1 && !pushed.contains(&pp) && is_cherry(pp, &leaf, &under) {
            pushed.insert(pp);
            heap.push(Reverse((prio_of(pp, &leaf), leftmost(pp), pp)));
        }
    }
    (steps, merges)
}

/// The leaves after the first `k` merges of a path, sorted by label.
pub fn state_at(leaves: &[(u128, u64)], merges: &[u128], k: usize) -> Vec<(u128, u64)> {
    let mut cur: BTreeMap<u128, u64> = leaves.iter().cloned().collect();
    for &p in &merges[..k] {
        let c = cur.remove(&(2 * p)).unwrap_or(0) + cur.remove(&(2 * p + 1)).unwrap_or(0);
        cur.insert(p, c);
    }
    cur.into_iter().collect()
}

/// The L1 distance between two histograms of one box from their leaves [(label, count)] (rp's NOTES.md Section 16),
/// in probabilities so that the root volume never enters. Finer: a recursion over the tree, where a node inside a
/// leaf of each histogram, or of one with no leaf of the other below it, adds |P_a - P_b| over the node, and any
/// other node splits. Coarser: the leaves of either histogram in no leaf of the other, each adding |P_a - P_b|.
pub fn l1(a: &[(u128, u64)], na: u64, b: &[(u128, u64)], nb: u64, finer: bool) -> f64 {
    let inside = |l: u128, node: u128| depth_of(l) >= depth_of(node) && l >> (depth_of(l) - depth_of(node)) == node;
    let covering = |leaves: &[(u128, u64)], node: u128| leaves.iter().find(|(l, _)| inside(node, *l)).copied();
    // the probability a histogram gives to node, if node is inside one of its leaves (or no leaf: 0)
    let mass = |leaves: &[(u128, u64)], n: u64, node: u128| {
        covering(leaves, node).map_or(0.0, |(l, c)| c as f64 / n as f64 * 0.5f64.powi((depth_of(node) - depth_of(l)) as i32))
    };
    let splits = |leaves: &[(u128, u64)], node: u128| {
        covering(leaves, node).is_none() && leaves.iter().any(|(l, _)| *l != node && inside(*l, node))
    };
    fn integral(node: u128, f: &dyn Fn(u128) -> Option<f64>) -> f64 {
        match f(node) {
            Some(x) => x,
            None => integral(2 * node, f) + integral(2 * node + 1, f),
        }
    }
    if finer {
        let at = |node: u128| {
            if splits(a, node) || splits(b, node) {
                None
            } else {
                Some((mass(a, na, node) - mass(b, nb, node)).abs())
            }
        };
        return integral(1, &at);
    }
    let mut outer: Vec<u128> = a.iter().map(|(l, _)| *l).filter(|l| covering(b, *l).map_or(true, |(o, _)| o == *l)).collect();
    outer.extend(b.iter().map(|(l, _)| *l).filter(|l| covering(a, *l).is_none()));
    let total = |leaves: &[(u128, u64)], n: u64, o: u128| leaves.iter().filter(|(l, _)| inside(*l, o)).map(|(_, c)| *c as f64 / n as f64).sum::<f64>();
    outer.iter().map(|o| (total(a, na, *o) - total(b, nb, *o)).abs()).sum()
}
