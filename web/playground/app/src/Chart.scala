package rpplay

/** One point of the coarsening-path chart. */
final case class PathPoint(nLeaves: Double, loocv: Double, pl: Double)

/** The coarsening-path chart's geometry, pure: SVG polyline coordinates in a width x height box with margins,
  * x = number of leaves (log scale), each series scaled to its own range (they differ in units).
  */
object Chart:
  val Margin = 28.0

  def xOf(n: Double, minN: Double, maxN: Double, width: Double): Double =
    val t = if maxN <= minN then 0.5 else (math.log(n) - math.log(minN)) / (math.log(maxN) - math.log(minN))
    Margin + t * (width - 2 * Margin)

  def yOf(v: Double, lo: Double, hi: Double, height: Double): Double =
    val t = if hi <= lo then 0.5 else (v - lo) / (hi - lo)
    height - Margin - t * (height - 2 * Margin)

  /** The "x,y x,y ..." of one series; NaN values (LOO-CV for n < 2) are left out. */
  def polyline(points: Seq[PathPoint], pick: PathPoint => Double, width: Double, height: Double): String =
    val valid = points.filter(p => !pick(p).isNaN)
    if valid.isEmpty then ""
    else
      val (minN, maxN) = (points.map(_.nLeaves).min, points.map(_.nLeaves).max)
      val (lo, hi) = (valid.map(pick).min, valid.map(pick).max)
      valid.map(p => f"${xOf(p.nLeaves, minN, maxN, width)}%.1f,${yOf(pick(p), lo, hi, height)}%.1f").mkString(" ")
