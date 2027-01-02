package rpplay

/** A 2-D data set, generated inside DuckDB from range(n) with hash-based uniforms (deterministic, as in the
  * extension's tests), and the density its points are drawn from (Truth). Points may fall outside the unit
  * square; rp_histogram counts them as n_skipped.
  */
final case class Dataset(name: String, point: String, density: (Double, Double) => Double)

object Datasets:
  /** A uniform in (0, 1) from hash(i, k). */
  def u(k: Int): String = s"((hash(i, $k) % 1000003) + 0.5) / 1000003.0"
  /** A standard normal (Box-Muller) from the uniforms k and k + 1. */
  def gauss(k: Int): String = s"(sqrt(-2 * ln(${u(k)})) * cos(2 * pi() * ${u(k + 1)}))"

  private def inUnit(v: Double): Boolean = v > 0 && v < 1
  import Truth.phi

  val uniform: Dataset = Dataset("Uniform", s"[${u(0)}, ${u(1)}]", (x, y) => if inUnit(x) && inUnit(y) then 1 else 0)
  private val (mx, my) = (Vector(0.3, 0.7, 0.45), Vector(0.3, 0.55, 0.78))
  val mixture: Dataset = Dataset(
    "Gaussian mixture (3 components)",
    s"[[0.3, 0.7, 0.45][i % 3 + 1] + 0.07 * ${gauss(0)}, [0.3, 0.55, 0.78][i % 3 + 1] + 0.07 * ${gauss(2)}]",
    (x, y) => (0 until 3).map(k => phi(x, mx(k), 0.07) * phi(y, my(k), 0.07)).sum / 3,
  )
  /** A curved, correlated band: y follows a parabola in x. */
  val banana: Dataset = Dataset(
    "Banana (correlated)",
    s"[0.5 + 0.4 * (2 * ${u(0)} - 1), 0.2 + 0.6 * (2 * ${u(0)} - 1) ** 2 + 0.04 * ${gauss(1)}]",
    (x, y) => if x > 0.1 && x < 0.9 then phi(y, 0.2 + 0.6 * math.pow((x - 0.5) / 0.4, 2), 0.04) / 0.8 else 0,
  )
  /** Flat steps at four heights: along x the density only changes where a step ends, along y it is a thin line.
    * With axes := 'data' LOO-CV picks a third of the leaves axes widest needs (171 against 575, at n = 10^4,
    * D = 20, threshold 10, guard 2), with the same held-out log-likelihood.
    */
  val staircase: Dataset = Dataset(
    "Staircase (flat steps at four heights)",
    s"[${u(0)}, 0.125 + 0.25 * floor(4 * ${u(0)}) + 0.01 * ${gauss(1)}]",
    (x, y) => if inUnit(x) then phi(y, 0.125 + 0.25 * math.floor(4 * x), 0.01) else 0,
  )
  /** Nine thin horizontal stripes: all the structure is along y. With axes := 'data' half the leaves (803 against
    * 1,625) and a held-out log-likelihood 0.11 higher per point, at the settings above.
    */
  val stripes: Dataset = Dataset(
    "Many fine stripes (9 horizontal)",
    s"[${u(0)}, (floor(9 * ${u(3)}) + 0.5) / 9 + 0.006 * ${gauss(1)}]",
    (x, y) => if inUnit(x) then (0 until 9).map(k => phi(y, (k + 0.5) / 9, 0.006)).sum / 9 else 0,
  )
  val all: Vector[Dataset] = Vector(uniform, mixture, banana, staircase, stripes)

/** One run's settings. */
final case class Settings(dataset: Dataset, n: Int, depth: Int, priority: String, threshold: Double,
                          method: String, tau: Double, axes: String = "widest", guard: Int = 1):
  /** Why rp would refuse these settings: an axis rule is fitted for SEB only, and MDE's validation cells lie on
    * the widest-side paving.
    */
  def problem: Option[String] =
    if axes != "data" then None
    else if priority != "seb" then Some("axes := 'data' needs priority seb: choose seb, or axes widest.")
    else if method == "mde" then
      Some("MDE compares the histogram with validation cells on the widest-side paving, so it needs axes widest; " +
        "choose another selection, or axes widest.")
    else None

/** The SQL a run executes, in order. The root box is the unit square. */
object Sql:
  val Box = "[0.0, 0.0], [1.0, 1.0]"

  def number(x: Double): String = if x == math.rint(x) && math.abs(x) < 1e15 then f"$x%.1f" else x.toString

  def points(s: Settings): String =
    s"CREATE OR REPLACE TABLE pts AS SELECT ${s.dataset.point} AS x FROM range(${s.n}) r(i)"

  def histogram(s: Settings): String =
    s"CREATE OR REPLACE TABLE hist AS SELECT rp_histogram(x, $Box, ${s.depth}, " +
      s"priority := '${s.priority}', threshold := ${number(s.threshold)}" +
      (if s.axes == "data" then s", axes := 'data', guard := ${s.guard}" else "") + ") AS h FROM pts"

  /** For 'mde': held-out validation points, n/2 new ones from the same data set (indices past the training
    * points'), and their histogram on the same box and depth, which rp_select reads the validation counts from.
    */
  val ValOffset = 2000000000L

  def validation(s: Settings): Seq[String] = Seq(
    s"CREATE OR REPLACE TABLE val AS SELECT ${s.dataset.point} AS x FROM range($ValOffset, ${ValOffset + s.n / 2}) r(i)",
    s"CREATE OR REPLACE TABLE vhist AS SELECT rp_histogram(x, $Box, ${s.depth}, " +
      s"priority := '${s.priority}', threshold := ${number(s.threshold)}) AS h FROM val")

  /** The histogram drawn: the threshold tree, or the state rp_select picks on its coarsening path. */
  def shown(s: Settings): String = s.method match
    case "none" => "CREATE OR REPLACE TABLE shown AS SELECT h FROM hist"
    case "mde" =>
      "CREATE OR REPLACE TABLE shown AS SELECT rp_select(h, method := 'mde', validation := (SELECT h FROM vhist)) AS h FROM hist"
    case m => s"CREATE OR REPLACE TABLE shown AS SELECT rp_select(h, method := '$m', tau := ${number(s.tau)}) AS h FROM hist"

  /** The statements that build the drawn histogram: the validation points first for 'mde'. */
  def selection(s: Settings): Seq[String] = (if s.method == "mde" then validation(s) else Nil) :+ shown(s)

  /** The drawn histogram's axis rule: the nodes cut along an axis other than their first widest side. */
  val rule: String = "SELECT r.label::VARCHAR AS label, r.axis AS axis FROM shown, unnest(shown.h.rule) t(r)"

  val leaves: String =
    "SELECT label::VARCHAR AS label, depth, count, volume, density FROM rp_leaves((SELECT h FROM shown))"

  /** The coarsening path, one row per number of leaves (lone-leaf merges keep the count, so several steps can
    * share one): the least LOO-CV score and the greatest penalised log-likelihood among them.
    */
  def path(s: Settings): String =
    s"SELECT n_leaves, min(loocv_score) AS loocv, max(loglik - penalty) AS pl " +
      s"FROM rp_coarsening_path((SELECT h FROM hist), tau := ${number(s.tau)}) GROUP BY n_leaves ORDER BY n_leaves"

  val summary: String =
    "SELECT h.n AS n, h.n_skipped AS skipped, len(h.cells) AS cells, len(h.leaves) AS leaves, " +
      "(SELECT len(h.leaves) FROM shown) AS shown, len(rp_select(h).leaves) AS loocv, " +
      "coalesce(len(h.rule), 0) AS moved FROM hist"

  val pointsXY: String = "SELECT x[1] AS x, x[2] AS y FROM pts"

  /** Everything a run executes, as the page shows it. */
  def script(s: Settings): String =
    (Seq(points(s), histogram(s)) ++ selection(s) ++ Seq(leaves, path(s))).mkString("", ";\n", ";")

/** "Scoring rows": the density of many rows under one histogram, by rp_density through a join and by
  * rp_density_scan with the histogram in a variable. The rows come from the same data set, at indices past the
  * training points', so they are new points from the same distribution.
  */
object Scoring:
  val Offset = 1000000000L

  def rows(s: Settings, m: Int): String =
    s"CREATE OR REPLACE TABLE score AS SELECT i - $Offset AS id, ${s.dataset.point} AS x " +
      s"FROM range($Offset, ${Offset + m}) r(i)"

  /** The histogram scored against: "hist" (the threshold tree) or "shown" (the one drawn). */
  def joined(table: String): String =
    s"SELECT count(*) AS rows, sum(rp_density(h, x)) AS total FROM score, $table"

  def setVariable(table: String): String = s"SET VARIABLE rp_h = (SELECT h FROM $table)"

  val scan: String =
    "SELECT count(*) AS rows, sum(density) AS total FROM rp_density_scan((SELECT id, x FROM score), getvariable('rp_h'))"

  /** The statements of a scoring run, as the page shows them. */
  def script(s: Settings, m: Int, table: String): String =
    Seq(rows(s, m), "-- rp_density: the histogram joined to the rows", joined(table),
      "-- rp_density_scan: the histogram set once, the rows streamed through", setVariable(table), scan)
      .map(q => if q.startsWith("--") then q else q + ";").mkString("\n")
