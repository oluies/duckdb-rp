package rpplay

/** An axis-aligned rectangle [x0, x1] x [y0, y1]. */
final case class Rect(x0: Double, x1: Double, y0: Double, y1: Double):
  def width: Double = x1 - x0
  def height: Double = y1 - y0

/** rp's regular paving in pure Scala, to draw the leaves it returns (NOTES.md, Sections 1-2; the C++ is
  * src/core/rp_label.cpp). A label is root = 1, left child 2n, right child 2n + 1; each split halves the box at
  * the midpoint (lo + hi) / 2 of its first widest coordinate (ties to the lowest index); x >= mid goes right.
  */
object Geometry:
  /** The axis split at each depth 0 .. depth - 1: widths halve, the first widest is split. */
  def splitOrder(lo: Vector[Double], hi: Vector[Double], depth: Int): Vector[Int] =
    val widths = lo.indices.map(i => hi(i) - lo(i)).toArray
    Vector.tabulate(depth) { _ =>
      val axis = widths.indices.foldLeft(0)((best, j) => if widths(best) < widths(j) then j else best)
      widths(axis) /= 2
      axis
    }

  def depthOf(label: BigInt): Int = label.bitLength - 1

  /** The box of a node: replays its path from the root, as rp_cell does for a point. */
  def box(label: BigInt, lo: Vector[Double], hi: Vector[Double]): (Vector[Double], Vector[Double]) =
    val depth = depthOf(label)
    val order = splitOrder(lo, hi, depth)
    (0 until depth).foldLeft((lo, hi)) { case ((l, h), step) =>
      val axis = order(step)
      val mid = (l(axis) + h(axis)) / 2.0
      if label.testBit(depth - 1 - step) then (l.updated(axis, mid), h) else (l, h.updated(axis, mid))
    }

  /** The rectangle of a node of a 2-D paving. */
  def rect(label: BigInt, lo: Vector[Double], hi: Vector[Double]): Rect =
    val (l, h) = box(label, lo, hi)
    Rect(l(0), h(0), l(1), h(1))

  /** The depth-`depth` cell of x, as rp_cell computes it: None outside the closed root box or for NaN. */
  def cellOf(x: Vector[Double], lo: Vector[Double], hi: Vector[Double], depth: Int): Option[BigInt] =
    if !x.indices.forall(i => x(i) >= lo(i) && x(i) <= hi(i)) then None
    else
      val order = splitOrder(lo, hi, depth)
      val (_, _, label) = (0 until depth).foldLeft((lo, hi, BigInt(1))) { case ((l, h, lab), step) =>
        val axis = order(step)
        val mid = (l(axis) + h(axis)) / 2.0
        if x(axis) >= mid then (l.updated(axis, mid), h, lab * 2 + 1) else (l, h.updated(axis, mid), lab * 2)
      }
      Some(label)
