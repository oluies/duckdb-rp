---
title: rp explained
sidebar_position: 3
---

# Regular paving histograms, explained

The formulas behind the extension, one at a time, with what each term does and where it comes from. A
[marimo](https://marimo.io) notebook goes through the same steps and checks every formula against the extension:
[**the notebook, rendered**](https://oluies.github.io/duckdb-rp/notebook/) (static), or run it yourself:

```sh
git clone https://github.com/oluies/duckdb-rp && cd duckdb-rp
GEN=ninja make release
RP_EXTENSION=$PWD/build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/rp_explained.py
```

The sources are the paper, R. Sainudiin, W. Tucker and T. Wiklund,
[*Scalable Multivariate Histograms*](https://arxiv.org/abs/2012.14847) (2020), and its Scala/Spark reference
implementation, [distributed-histogram-trees](https://gitlab.com/tilowiklund/distributed-histogram-trees) with
its maintained continuation [SparksInTheDark](https://github.com/gallenaxel/SparksInTheDark). From
SparkDensityTree v0.2.0 on, the reference is the book R. Sainudiin,
[*ScaSCatBiT*](https://vake.works/books/ScaSCatBiT/), which combines and extends the paper; section 14 uses
it through [SparkDensityTree](https://git.vake.works/lamastex/SparkDensityTree) (mirrored to
[GitHub](https://github.com/lamastex/SparkDensityTree)) and the Lean proofs of
[ProveDog](https://git.vake.works/lamastex/provedog) (mirrored to [GitHub](https://github.com/lamastex/provedog)). Where the paper and
the code disagree, the choice made and its reason are in
[NOTES.md](https://github.com/oluies/duckdb-rp/blob/main/NOTES.md). `make compare_reference` runs
SparksInTheDark next to rp: the leaves, the coarsening paths and both scores agree exactly.

## 1. Cells are nodes of a binary tree

A *regular paving* starts from a root box $\boldsymbol{x}_\rho = [\underline{x}_1, \overline{x}_1] \times \dots
\times [\underline{x}_d, \overline{x}_d]$ and bisects boxes again and again. Each box is a node of the infinite
binary tree, numbered

$$
\text{root} = 1, \qquad \text{left}(v) = 2v, \qquad \text{right}(v) = 2v + 1 .
$$

- The binary digits after the leading 1 are the path from the root: 0 for a left step, 1 for a right step.
  `13 = 0b1101` is right, left, right.
- $\operatorname{depth}(v) = \lfloor \log_2 v \rfloor$, the index of the most significant bit.
- The ancestor $k$ levels up is $v \gg k$, so the cell at depth $j$ holding a depth-$D$ cell $v$ is
  $v \gg (D - j)$.

A label at depth $D$ needs $D + 1$ bits. rp stores labels as `UHUGEINT`, so $D \le 127$.

## 2. Where a box is split

Each box is split at the **midpoint of its first widest side**:

$$
\iota = \min \Bigl(\operatorname*{argmax}_i \operatorname{wid}(\boldsymbol{x}_i)\Bigr), \qquad
\operatorname{mid}(\boldsymbol{x}_\iota) = \frac{\underline{x}_\iota + \overline{x}_\iota}{2}.
$$

- *Widest*: boxes stay as close to cubes as the root allows.
- *First*: ties go to the lowest coordinate, so the axis depends only on the depth. All boxes at depth $k$
  have the same widths, so the split order is computed once from the root.
- A point goes **right if $x_\iota \ge \operatorname{mid}$**, left otherwise. The left child is half-open,
  $[\underline{x}_\iota, \operatorname{mid})$, as in the paper and SparksInTheDark's labeller. The root box is
  closed, so a point on $\overline{x}$ is inside.

`rp_cell(x, lo, hi, D)` follows a point down $D$ levels in $O(D)$, halving the current box each time. It
computes the midpoint exactly as above, on the current box, so labels match the reference bit for bit.

## 3. Volume

Every split halves the volume, so a cell's volume depends only on its depth:

$$
\operatorname{vol}(v) = \operatorname{vol}(\boldsymbol{x}_\rho) \cdot 2^{-\operatorname{depth}(v)},
\qquad \operatorname{vol}(\boldsymbol{x}_\rho) = \prod_{i=1}^{d} (\overline{x}_i - \underline{x}_i).
$$

## 4. The histogram

For $n$ points and the leaves $\mathbb{L}(s)$ of a paving $s$, the density is constant on each leaf:

$$
f_n(x) = \sum_{v \in \mathbb{L}(s)} \mathbb{1}_{\boldsymbol{x}_v}(x) \, \frac{\#\boldsymbol{x}_v}{n \operatorname{vol}(v)} .
$$

- $\#\boldsymbol{x}_v$ is the number of points in leaf $v$. Only non-empty leaves are stored, and the density is 0
  elsewhere.
- $\sum_v \frac{\#\boldsymbol{x}_v}{n \operatorname{vol}(v)} \operatorname{vol}(v) = 1$: it integrates to one. The
  tests check $\sum$ `density * volume` $= 1$ to $10^{-9}$.
- It is the maximum likelihood estimate among functions constant on the leaves.

`rp_density(h, x)` finds the leaf holding $x$ by binary search over the leaves in left-to-right order, in
$O(D + \log |\mathbb{L}|)$.

## 5. Which cells are split: SEB and SPC

A cell is split while its **priority** is above a threshold $\overline{\psi}$ and it is above depth $D$.
There are two priorities.

**Statistically equivalent blocks (SEB)**, `priority := 'seb'`:

$$
\psi(v) = \#\boldsymbol{x}_v, \qquad \text{split while } \#\boldsymbol{x}_v > \overline{\psi} \quad (\text{default } 10).
$$

Cells are split until each holds at most $\overline{\psi}$ points, so dense regions get small cells.

**Support carving (SPC)**, `priority := 'spc'`:

$$
\Xi(v) = \Bigl(1 - \frac{\#\boldsymbol{x}_v}{n}\Bigr) \frac{\operatorname{vol}(v)}{\operatorname{vol}(\boldsymbol{x}_\rho)},
\qquad \text{split while } \#\boldsymbol{x}_v > \tfrac{n}{2} \ \text{ or } \ \Xi(v) > \overline{\psi} \quad (\text{default } 0.001).
$$

- $1 - \#\boldsymbol{x}_v / n$ is large where few points are, and the volume factor makes it large for big cells.
  SPC splits big, sparse cells first, carving empty space away from the data's support.
- The volume is divided by the root volume, so the threshold does not depend on the units of `lo`/`hi`.
- **$\#\boldsymbol{x}_v > n/2$**: the root holds every point, so $\Xi(\text{root}) = 0$ and it would never split. The
  reference's split rule has the same extra term. (The reference writes `count/totalCount` with integer
  division; rp divides as real numbers.)

## 6. One pass over the data

The reference splits in rounds. It counts points per cell (`countByKey`), splits every cell above the
threshold, and repeats. Splitting all such cells at once reaches the same final tree as splitting them one
at a time, in priority order (paper, Section 3). rp needs only one pass:

1. Each point gets its depth-$D$ cell, `rp_cell(x, lo, hi, D)`, in $O(D)$.
2. The counts per depth-$D$ cell are aggregated: `rp_histogram` in a hash map per thread, or
   `rp_histogram_stream` as a `GROUP BY` that spills.
3. The tree is built top-down from the sorted $(\text{label}_D, \text{count})$ table. A cell at depth $k$ covers
   the contiguous run of depth-$D$ labels with $\text{label} \gg (D-k) = v$, so its count is a range sum.
   Its volume is $\operatorname{vol}(\boldsymbol{x}_\rho) 2^{-k}$. Its priority needs nothing else.

The depth-$D$ counts are therefore a **sufficient statistic**. They are kept in the result (`cells`), which
is what makes merging exact (Section 11).

## 7. Coarsening: back along the path

The sequential algorithm (the paper's PQMC) produces a path $s(0), s(1), \dots$ of ever finer pavings, one split
at a time. rp builds the last tree directly. The path is recovered **backwards** by merges (the paper's
backtracking algorithm, the reference's `backtrackWithNodes`):

- A **cherry** is an internal node whose current leaves are its children: two leaves, or one leaf and an
  empty sibling. Merging it replaces its children by one leaf.
- The cherry with the **least priority** is merged first, its priority computed from its own count (the sum of
  its children's) and volume. That is the reverse of splitting the highest priority first. Ties go to the
  leftmost cherry (the one whose leftmost depth-$D$ cell comes first), as in SparkDensityTree v0.2.0, so each
  merge depends only on the current histogram.

`rp_coarsening_path(h)` lists every state from $s(T)$, the histogram, down to the root. The number of leaves
never increases along it, and drops by one on a two-leaf merge.

## 8. Log-likelihood and penalty

$$
\log L(f_n) = \sum_{v \in \mathbb{L}} \#\boldsymbol{x}_v \log \frac{\#\boldsymbol{x}_v}{n \operatorname{vol}(v)},
\qquad
\text{penalty} = \frac{m}{\tau}, \quad m = |\{v \in \mathbb{L} : \#\boldsymbol{x}_v > 0\}| .
$$

- $\log L$ grows as the leaves get finer: a perfect fit has every point in its own tiny cell.
- The penalty charges $1/\tau$ per leaf. A small $\tau$ wants few leaves.
- $m$ counts non-empty leaves, as the reference does (`counts.size`). The paper writes $|\mathbb{L}(s)|$.
- The penalised log-likelihood, $\log L - m/\tau$, is the paper's MAP objective. The reference adds the constant
  $\log(e^{1/\tau} - 1)$, which does not change which state is best, so rp leaves it out.

## 9. Leave-one-out cross-validation

Stone's estimate of the $L_2$ risk $\int (f_n - f)^2$:

$$
\widehat{J} = \int f_n^2 - \frac{2}{n} \sum_{i=1}^{n} f_n^{(-i)}(x_i)
= \sum_{v \in \mathbb{L}} \left[ \frac{(\#\boldsymbol{x}_v / n)^2}{\operatorname{vol}(v)}
- \frac{2\, \#\boldsymbol{x}_v (\#\boldsymbol{x}_v - 1)}{\operatorname{vol}(v)\, n (n-1)} \right].
$$

- $\int f_n^2 = \sum_v (\#\boldsymbol{x}_v / n)^2 / \operatorname{vol}(v)$, since $f_n$ is constant on each leaf.
- Leaving point $i$ out of its leaf $v$ leaves $\#\boldsymbol{x}_v - 1$ points among $n - 1$. Summing over the
  $\#\boldsymbol{x}_v$ points of each leaf gives the second term.
- The partition is held fixed when a point is left out. The reference calls this approximate for that reason.
- Lower is better. `rp_coarsening_path` returns it as `loocv_score` (NULL when $n < 2$).

## 10. Selection

`rp_select(h, method := 'loocv' | 'penalised', tau := 1.0)` walks the path and returns the state with the
**least** $\widehat{J}$, or the **greatest** $\log L - m/\tau$. Ties go to the earliest, finest state, like the
reference's strict comparisons. The selected histogram keeps the original cells, so it can be stored, merged
or selected again.

`method := 'mde'` is the third choice, the minimum distance estimate (SparkDensityTree's `getMDE`): it scores
states against held-out validation points instead (`validation :=` a histogram of them; [functions](functions.md#rp_select)).

## 11. Merging is exact

Data split across processes or files gives one histogram each. `rp_merge_states(a, b)` adds the depth-$D$ counts
label by label, and rebuilds the tree:

$$
\#\boldsymbol{x}_v^{(a \cup b)} = \#\boldsymbol{x}_v^{(a)} + \#\boldsymbol{x}_v^{(b)} \quad \text{for every depth-}D \text{ cell } v .
$$

Thresholded leaves alone would not merge correctly. Two halves with 2 points each in a cell, at threshold 3,
are each a single leaf, but together the cell holds 4 and must split. The test suite has this case. Both
histograms must have the same root box, $D$, priority and threshold.

## 12. The L1 distance between two histograms

Not from the paper: rp's own measure of how far two histograms' densities are apart, for comparing windows of
data. On the same root box,

$$
L_1(a, b) = \int |f_a - f_b| \, d\boldsymbol{x} \in [0, 2],
$$

and half of it is the largest difference in probability the two give to any one set. Both densities are constant
on each leaf and 0 outside the leaves, so the integral is a sum of $|f_a - f_b| \operatorname{vol}$ over the
pieces where a leaf of $a$ meets a leaf of $b$, and of $f \operatorname{vol}$ over the parts of either histogram's
leaves that no leaf of the other covers. Two histograms with no overlap get the whole of both, $1 + 1 = 2$. `rp_l1_distance` visits the pieces in one merge of the two leaf
lists; `at := 'coarser'` compares $|P_a - P_b|$ on the coarser of the two leaves instead. The notebook recomputes
it by a recursion over the tree and asserts it against rp. Details: [SQL functions](./functions.md#rp_l1_distance-rp_l1_parts)
and NOTES.md, Section 16.

## 13. Same correlations, different densities

**The point:** five datasets can have exactly the same correlations and still be completely different problems.
Correlation sees no difference between them; rp, which estimates the whole density, does.

**The data** is the article's
([*Identical correlation matrices hid a 32.6-point MLP accuracy gap*](https://towardsdatascience.com/identical-correlation-matrices-hid-a-326-point-mlp-accuracy-gap/),
Emmimal P Alexander), generated by its own code ([Emmimal/correlation-blind](https://github.com/Emmimal/correlation-blind),
MIT). Five labelled datasets of two columns all have the correlations $r(x_1, x_2) = 0.2$ and
$r(x_1, y) = r(x_2, y) = 0.3$, with the class $y = \pm 1$; one MLP gets anything from 66% to 99% on them.

**What rp computes** (the columns marked *rp*): one histogram per class, and then the $L_1$ distance between the two
class densities, 0 when the classes have the same density and 2 when they never overlap. With equal classes no
classifier can beat $\tfrac12 + \tfrac14 L_1$, and predicting the class whose density is higher is itself a
classifier. The last column is the article's MLP, for comparison; nothing here trains a network.

| dataset | correlations $r(x_1,x_2)$, $r(x_1,y)$, $r(x_2,y)$ | *rp:* $L_1$ between the classes | *rp:* accuracy ceiling | *rp:* classifier, test accuracy | the article's MLP |
|---|---|---|---|---|---|
| Gaussian | 0.200, 0.300, 0.300 | **0.711** | 0.678 | 0.657 | 0.663 |
| Heavy-tailed | 0.200, 0.300, 0.300 | **0.911** | 0.728 | 0.706 | 0.720 |
| Clusters | 0.200, 0.300, 0.300 | **1.462** | 0.866 | 0.861 | 0.885 |
| Rings | 0.200, 0.300, 0.300 | **1.769** | 0.942 | 0.936 | 0.953 |
| XOR-like | 0.200, 0.300, 0.300 | **1.975** | 0.994 | 0.991 | 0.990 |

**Reading the table.** The correlations column is the same on every row: by correlation the five datasets are one.
rp's $L_1$ column is not: from 0.71, where the two classes overlap a lot, to 1.97, where they barely overlap.
Sorted by rp's $L_1$, the rows are also sorted by the MLP's accuracy, so rp's measurement is the difference that
decides how learnable each dataset is. rp's own classifier comes within 0.024 of the MLP on every dataset. For the
Gaussian the exact ceiling is 0.6628; rp's estimate reads 0.678, a little high, as sampling noise makes it. rp's
figures are one data seed; the MLP's are the article's means over 25 networks.

### Anscombe's quartet

The classic of the kind: four datasets of 11 points (F. J. Anscombe, *Graphs in Statistical Analysis*, The American
Statistician 27(1): 17–21, 1973) with the same means, variances, correlation 0.816 and regression line
y = 3.00 + 0.500x. The notebook draws rp's leaves for each, and the $L_1$ distances between them at three
resolutions:

| *rp:* $L_1$ at | I–II | I–III | I–IV | II–III | II–IV | III–IV |
|---|---|---|---|---|---|---|
| D = 4, threshold 1 | 0.36 | 0.73 | 1.45 | 0.73 | 1.64 | 1.27 |
| D = 6, threshold 1 | 0.55 | 0.82 | 1.77 | 1.09 | 1.64 | 1.64 |
| D = 10, threshold 2 | 0.73 | 0.82 | 1.72 | 1.09 | 1.82 | 1.73 |

Dataset IV, ten points on one vertical line and one outlier, is far from each of the others at every resolution.
Among I, II and III the distances move with the resolution: 11 points are too few for a histogram to say how
different those shapes are.

### The Datasaurus Dozen

Its successor: thirteen datasets of 142 points, one of them a dinosaur, with the same means, standard deviations
and correlation to two decimals (J. Matejka and G. Fitzmaurice, *Same Stats, Different Graphs*, CHI 2017; data
from the `datasauRus` R package, MIT). With 142 points rp's leaves follow each shape, and all 78 pairs are far
apart at every resolution:

| *rp:* $L_1$ at | closest pair | median of the 78 pairs | farthest pair |
|---|---|---|---|
| D = 8, threshold 3 | 0.94 (dino, slant_down) | 1.45 | 1.92 (dots, wide_lines) |
| D = 10, threshold 3 | 1.00 (dino, slant_up) | 1.59 | 1.97 (x_shape, dots) |
| D = 12, threshold 2 | 1.14 (dino, slant_up) | 1.72 | 1.98 (dots, circle) |

## 14. Heavy tails: the root box and the depth

For data with heavy tails no hand-chosen box works: a small box drops the tail, and a box around all the data is so
wide that a fixed depth leaves the centre in a few large cells. SparkDensityTree v0.2.0 builds the root box from the
data's hull with power-of-two sides (`rp_root_box`), so every midpoint below it is an exact double, and counts the
depth from the unit scale, $D = L + \lceil \log_2 n \rceil$ with $L$ = `unit_depth`. The notebook fits samples of
the standard Cauchy density, which has no mean, four ways with the count limit $\lceil \sqrt n \rceil$, and gives
each estimate's exact $L_1$ error against the true density:

| $n$ | fixed box $[-10, 10)$, $D$ = 20 | *arm B*: hull box, depth from the root | *arm A*: hull box, depth from the unit scale | *arm C*: $x/(1+\vert x\vert)$ onto $[-1, 1)$ |
|---|---|---|---|---|
| 1,000 | 0.210 | 0.680 | 0.191 ($D$ = 22) | **0.169** ($D$ = 11) |
| 10,000 | 0.153 | 0.375 | 0.104 ($D$ = 29) | **0.091** ($D$ = 15) |
| 100,000 | 0.115 | 0.366 | 0.062 ($D$ = 35) | **0.054** ($D$ = 18) |

Arms A and C keep improving as $n$ grows; arm B stalls near 0.37. The fixed box can never pass 0.063, the mass of
the density outside it, and arms A and C are below that at $n$ = 100,000.

**Arm C** needs no hull, no second pass and no new function: map each coordinate by $t(x) = x / (1 + |x|)$ onto
$[-1, 1)$, build the histogram there at depth $d + \lceil c \log_2 n \rceil$ (the box $[-1, 1)^d$ has unit depth
$d$), and map its density back with the Jacobian, $\hat f(x) = h(t(x)) \prod_j (1 + |x_j|)^{-2}$. Its depth stays
small (18 above, against arm A's 35), well inside rp's limit of 127. In SQL, for one coordinate and
$n$ = 100,000 ($D$ = 1 + 17, the count limit 317):

```sql
CREATE TABLE hc AS SELECT rp_histogram([x / (1 + abs(x))], [-1.0], [1.0], 18, threshold := 317) AS h FROM pts;
SELECT x, rp_density(h, [x / (1 + abs(x))]) / pow(1 + abs(x), 2) AS density FROM pts, hc;
```

(In $d$ dimensions, map every coordinate and divide by the product of the $(1 + |x_j|)^2$.) The $L_1$ error is the
same on either side of the map, $\int |\hat f - f| \, dx = \int_{-1}^{1} |h - g| \, dt$ with $g$ the density of
$t(X)$, which is how the notebook computes it exactly. The notebook plots the three histograms against the
density on a log scale, and the errors against $n$. NOTES.md, Section 18, has the design.

## 15. Dependence beyond correlation

Correlation measures only linear dependence: two columns can be completely dependent, one a function of the other,
and still have correlation 0. If $x$ and $y$ are independent, the density of the pairs is the product of the two
marginals, and shuffling the $y$ column gives a sample from exactly that product. So the $L_1$ distance between rp's
histogram of the pairs and of the shuffled pairs measures dependence of any shape: 0 for independent columns, up to
2. It is the idea behind HSIC, which Kornblith et al.
([*Similarity of Neural Network Representations Revisited*](https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf),
ICML 2019) normalise into centered kernel alignment (CKA):

| pairs $(x, y)$, 4,000 each | Pearson $r$ | linear CKA ($= r^2$) | RBF CKA | *rp:* $L_1$(pairs, shuffled pairs) |
|---|---|---|---|---|
| independent | +0.001 | 0.000 | 0.003 | **0.181** |
| linear, $y = x$ + noise | +0.895 | 0.802 | 0.405 | **0.973** |
| parabola, $y = x^2$ + noise | −0.005 | 0.000 | 0.443 | **1.272** |
| circle | −0.016 | 0.000 | 0.209 | **1.312** |
| section 13's Gaussian | +0.200 | 0.040 | 0.011 | **0.271** |
| section 13's XOR-like | +0.200 | 0.040 | 0.221 | **1.820** |

A finite sample's histogram is never exactly the density, so independent columns read 0.18, not 0: that is the
level to compare with. The parabola and the circle are far above it while their correlation is about 0. RBF CKA sees
them too, more weakly, and needs $n \times n$ kernel matrices (here on 1,500 of the pairs); rp's measure runs in SQL
on the whole sample. Section 13's five datasets all have $r$ = 0.200; rp puts their dependence anywhere from 0.25 to
1.82.
