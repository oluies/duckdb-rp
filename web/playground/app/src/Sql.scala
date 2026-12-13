package rpplay

/** A 2-D data set, generated inside DuckDB from range(n) with hash-based uniforms (deterministic, as in the
  * extension's tests). Points may fall outside the unit square; rp_histogram counts them as n_skipped.
  */
final case class Dataset(name: String, point: String)

object Datasets:
  /** A uniform in (0, 1) from hash(i, k). */
  def u(k: Int): String = s"((hash(i, $k) % 1000003) + 0.5) / 1000003.0"
  /** A standard normal (Box-Muller) from the uniforms k and k + 1. */
  def gauss(k: Int): String = s"(sqrt(-2 * ln(${u(k)})) * cos(2 * pi() * ${u(k + 1)}))"

  val uniform: Dataset = Dataset("Uniform", s"[${u(0)}, ${u(1)}]")
  val mixture: Dataset = Dataset(
    "Gaussian mixture (3 components)",
    s"[[0.3, 0.7, 0.45][i % 3 + 1] + 0.07 * ${gauss(0)}, [0.3, 0.55, 0.78][i % 3 + 1] + 0.07 * ${gauss(2)}]",
  )
  /** A curved, correlated band: y follows a parabola in x. */
  val banana: Dataset = Dataset(
    "Banana (correlated)",
    s"[0.5 + 0.4 * (2 * ${u(0)} - 1), 0.2 + 0.6 * (2 * ${u(0)} - 1) ** 2 + 0.04 * ${gauss(1)}]",
  )
  val all: Vector[Dataset] = Vector(uniform, mixture, banana)

/** One run's settings. */
final case class Settings(dataset: Dataset, n: Int, depth: Int, priority: String, threshold: Double,
                          method: String, tau: Double)

/** The SQL a run executes, in order. The root box is the unit square. */
object Sql:
  val Box = "[0.0, 0.0], [1.0, 1.0]"

  def number(x: Double): String = if x == math.rint(x) && math.abs(x) < 1e15 then f"$x%.1f" else x.toString

  def points(s: Settings): String =
    s"CREATE OR REPLACE TABLE pts AS SELECT ${s.dataset.point} AS x FROM range(${s.n}) r(i)"

  def histogram(s: Settings): String =
    s"CREATE OR REPLACE TABLE hist AS SELECT rp_histogram(x, $Box, ${s.depth}, " +
      s"priority := '${s.priority}', threshold := ${number(s.threshold)}) AS h FROM pts"

  /** The histogram drawn: the threshold tree, or the state rp_select picks on its coarsening path. */
  def shown(s: Settings): String =
    if s.method == "none" then "CREATE OR REPLACE TABLE shown AS SELECT h FROM hist"
    else s"CREATE OR REPLACE TABLE shown AS SELECT rp_select(h, method := '${s.method}', tau := ${number(s.tau)}) AS h FROM hist"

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
      "(SELECT len(h.leaves) FROM shown) AS shown FROM hist"

  val pointsXY: String = "SELECT x[1] AS x, x[2] AS y FROM pts"

  /** Everything a run executes, as the page shows it. */
  def script(s: Settings): String =
    Seq(points(s), histogram(s), shown(s), leaves, path(s)).mkString("", ";\n", ";")
