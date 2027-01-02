package rpplay

/** The distribution a data set's points are drawn from, and the histogram, as rasters of the unit square: one
  * density per pixel centre, row 0 at the top (y near 1). Their L1 distance is the playground's measure of how
  * close a histogram is to the truth.
  */
object Truth:
  /** Pixels per side. The thinnest structure (the fine stripes, sd 0.006) spans about three pixels per sd. */
  val N = 512
  private val Sqrt2Pi = math.sqrt(2 * math.Pi)

  /** The normal density with mean mu and standard deviation s. */
  def phi(z: Double, mu: Double, s: Double): Double =
    val t = (z - mu) / s
    math.exp(-0.5 * t * t) / (s * Sqrt2Pi)

  /** f at the pixel centres. */
  def raster(f: (Double, Double) => Double, n: Int = N): Array[Double] =
    val out = new Array[Double](n * n)
    for r <- 0 until n; c <- 0 until n do out(r * n + c) = f((c + 0.5) / n, 1 - (r + 0.5) / n)
    out

  /** The histogram at the pixel centres: the density of the leaf holding each (x >= a cut goes right or up, as
    * in rp), 0 where no leaf is. Each leaf fills the pixels whose centres lie in [x0, x1) x [y0, y1).
    */
  def histogram(leaves: Seq[LeafRow], rule: Map[BigInt, Int], n: Int = N): Array[Double] =
    val out = new Array[Double](n * n)
    val (lo, hi) = (Vector(0.0, 0.0), Vector(1.0, 1.0))
    for leaf <- leaves do
      val b = Geometry.rect(leaf.label, lo, hi, rule)
      val (c0, c1) = (math.max(0, math.ceil(n * b.x0 - 0.5).toInt), math.min(n, math.ceil(n * b.x1 - 0.5).toInt))
      val (r0, r1) = (math.max(0, math.floor(n * (1 - b.y1) - 0.5).toInt + 1),
        math.min(n - 1, math.floor(n * (1 - b.y0) - 0.5).toInt))
      for r <- r0 to r1; c <- c0 until c1 do out(r * n + c) = leaf.density
    out

  /** The L1 distance of two rasters of the unit square: 0 for the same density, 2 for disjoint ones. */
  def l1(a: Array[Double], b: Array[Double]): Double =
    var s = 0.0
    var i = 0
    while i < a.length do
      s += math.abs(a(i) - b(i))
      i += 1
    s / a.length

  /** The integral of a raster over the unit square. */
  def mass(a: Array[Double]): Double = a.sum / a.length
