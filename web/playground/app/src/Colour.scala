package rpplay

/** A sequential colour scale for densities: log-scaled between the smallest and largest density shown,
  * interpolated through five viridis stops (dark blue to yellow), so equal ratios read as equal steps.
  */
object Colour:
  private val Stops: Vector[(Int, Int, Int)] =
    Vector((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37))

  /** t in [0, 1] (clamped) to its red, green and blue. */
  def rgb(t: Double): (Int, Int, Int) =
    val u = math.max(0.0, math.min(1.0, if t.isNaN then 0.0 else t)) * (Stops.size - 1)
    val i = math.min(Stops.size - 2, u.toInt)
    val f = u - i
    val ((r0, g0, b0), (r1, g1, b1)) = (Stops(i), Stops(i + 1))
    def mix(a: Int, b: Int): Int = math.round(a + (b - a) * f).toInt
    (mix(r0, r1), mix(g0, g1), mix(b0, b1))

  /** t in [0, 1] (clamped) to an rgb() colour. */
  def ramp(t: Double): String =
    val (r, g, b) = rgb(t)
    s"rgb($r, $g, $b)"

  /** Where density d falls between lo and hi on a log scale (0 when all densities are equal). */
  def position(d: Double, lo: Double, hi: Double): Double =
    if hi <= lo || d <= 0 then 0.0 else (math.log(d) - math.log(lo)) / (math.log(hi) - math.log(lo))
