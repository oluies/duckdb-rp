// Driver for `RP_REFERENCE=sdt make compare_reference`, the L1 distance (NOTES.md, Section 16): SparkDensityTree v0.2.0
// (Apache-2.0) has no L1 distance between two estimates, so its L1 error evaluator (l1mde.refined.L1Evaluator) is
// used on rp's histograms, rebuilt from rp's leaves by LeafHistogram.fromCounts on the root box [0, 2^s_1) x ...:
//
//   exact.csv  hist,value: exactAgainstUniform(the uniform density on the root box, the histogram), which rp gives as
//              rp_l1_distance(h, a histogram whose one leaf is the root)
//   mc.csv     a,b,value,stderr: monteCarlo(f = histogram b as a density to sample, f_n = histogram a), which rp gives
//              as rp_l1_distance(a, b)
//
//   CompareL1 <leaves.csv: hist,label,count> <sizes.csv: hist,n> <sideExp,..> <a:b,..> <draws> <outdir>
//
// rp's paving and ExactRootBox's agree on a box of power-of-two sides from 0: the first widest side is cut, ties to
// the lowest axis, and a heap code names the same cell (NOTES.md, Sections 1-2).
package rpcheck

import java.io.{File, PrintWriter}
import java.util.Locale

import scala.io.Source

import l1mde.refined.{Cells, ExactRootBox, L1Evaluator, LeafHistogram, Rng, TestDensity, UniformBox}

/** A histogram as a density to draw from: a leaf by its probability, then a uniform point in its cell. */
final class HistogramDensity(root: ExactRootBox, h: LeafHistogram, counts: Seq[(BigInt, Long)], n: Long)
    extends TestDensity {
  val dim: Int = root.dim
  private val labels = counts.map(_._1).toArray
  private val cumulative = counts.map(_._2.toDouble / n).scanLeft(0.0)(_ + _).tail.toArray
  private val cells = labels.map(Cells.bounds(root, _))
  // a cell narrower than the spacing of doubles at its coordinates has lo == hi, and draw would never end
  require(cells.forall(_.forall { case (lo, hi) => lo < hi }), "HistogramDensity: a cell too narrow to sample in doubles")

  def draw(r: Rng): Array[Double] = {
    val u = r.uniform() * cumulative.last
    var i = java.util.Arrays.binarySearch(cumulative, u)
    i = if (i >= 0) i + 1 else -i - 1
    val cell = cells(math.min(i, cells.length - 1))
    cell.map { case (lo, hi) => var x = hi; while (x >= hi) x = lo + (hi - lo) * r.uniform(); x }
  }

  def logDensity(x: Array[Double]): Double = {
    val v = h.heightAt(x)
    if (v == 0.0) Double.NegativeInfinity else math.log(v)
  }

  def positiveEverywhere: Boolean = false
}

object CompareL1 {
  def write(path: String)(lines: Iterator[String]): Unit = {
    val out = new PrintWriter(new File(path))
    try lines.foreach(out.println) finally out.close()
  }

  def main(args: Array[String]): Unit = {
    val Array(leavesCsv, sizesCsv, sidesS, pairsS, drawsS, outdir) = args
    val sides = sidesS.split(",").map(_.toInt).toVector
    val root = ExactRootBox(Vector.fill(sides.length)(BigInt(0)), Vector.fill(sides.length)(0), sides)
    val leaves = Source.fromFile(leavesCsv).getLines().map(_.split(",")).toSeq
      .groupBy(_(0)).map { case (k, rows) => k -> rows.map(r => (BigInt(r(1)), r(2).toLong)) }
    val sizes = Source.fromFile(sizesCsv).getLines().map(_.split(",")).map(r => r(0) -> r(1).toLong).toMap
    val hist = leaves.map { case (k, c) => k -> LeafHistogram.fromCounts(root, c.toMap, sizes(k)) }
    val uniform = new UniformBox(Array.fill(sides.length)(0.0), sides.map(s => java.lang.Math.scalb(1.0, s)).toArray)

    write(s"$outdir/exact.csv")(hist.toSeq.sortBy(_._1).iterator.map { case (k, h) =>
      "%s,%.17g".formatLocal(Locale.ROOT, k, L1Evaluator.exactAgainstUniform(uniform, h).value)
    })
    val draws = drawsS.toInt
    write(s"$outdir/mc.csv")(pairsS.split(",").iterator.zipWithIndex.map { case (pair, i) =>
      val Array(a, b) = pair.split(":")
      val f = new HistogramDensity(root, hist(b), leaves(b), sizes(b))
      val est = L1Evaluator.monteCarlo(f, hist(a), draws, new Rng(1000L + i))
      "%s,%s,%.17g,%.17g".formatLocal(Locale.ROOT, a, b, est.value, est.stdErr)
    })
  }
}
