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

  /** rho_0: the first widest side (ties to the lowest index). */
  def firstWidest(widths: IndexedSeq[Double]): Int =
    widths.indices.foldLeft(0)((best, j) => if widths(best) < widths(j) then j else best)

  /** The box of a node: replays its path from the root, as rp_cell does for a point. Under an axis rule
    * (axes := 'data'; the histogram's `rule`, node -> axis for the cuts the data moved) a listed node is cut
    * along its axis, every other one along the first widest side of its own box (rp's CellOfRule); with no
    * rule that is the split order by depth.
    */
  def box(label: BigInt, lo: Vector[Double], hi: Vector[Double],
          rule: Map[BigInt, Int] = Map.empty): (Vector[Double], Vector[Double]) =
    val depth = depthOf(label)
    val widths = lo.indices.map(i => hi(i) - lo(i)).toArray // halved exactly, as rp's side lengths
    val (l, h, _) = (0 until depth).foldLeft((lo, hi, BigInt(1))) { case ((l, h, node), step) =>
      val axis = rule.getOrElse(node, firstWidest(widths.toIndexedSeq))
      widths(axis) /= 2
      val mid = (l(axis) + h(axis)) / 2.0
      val right = label.testBit(depth - 1 - step)
      if right then (l.updated(axis, mid), h, node * 2 + 1) else (l, h.updated(axis, mid), node * 2)
    }
    (l, h)

  /** The rectangle of a node of a 2-D paving. */
  def rect(label: BigInt, lo: Vector[Double], hi: Vector[Double], rule: Map[BigInt, Int] = Map.empty): Rect =
    val (l, h) = box(label, lo, hi, rule)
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
