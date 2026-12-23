// Driver for `make compare_reference`: runs the SparksInTheDark reference (Apache-2.0, Wiklund, Graner,
// Sandstedt) on a CSV of points and writes what rp is compared against. Compiled together with the reference's
// sources, which tools/reference/compare.py checks out into build/reference (not part of this repository).
//
//   Compare <points.csv> <lo,..> <hi,..> <depth> <countLimit> <outdir>
//
// Writes, one value per line:
//   leaves.csv      label,count of mergeLeavesHistogram(quickToLabeled(points, depth), countLimit)   (SEB)
//   path_seb.csv    step,merged,n_leaves,loglik,loocv along backtrackWithNodes, priority (count, start, label)
//   path_spc.csv    the same with priority ((1 - c/n) v, start, label)
//   path_seb_plain.csv  the SEB path with the count alone as priority: ties are left to the reference's queue,
//                   by heap layout at c0a1837 and left to right from v0.2.0 on (CHANGES-2026.md, fix 7)
// start = label << (depth - its depth), the cherry's leftmost depth-D cell: ties go to the leftmost cherry, and on
// equal starts to the ancestor, which is v0.2.0's own rule (cherryMergeOrder), passed in the priority so that the
// tie rule is the same at c0a1837, whose queue orders by priority alone.
package co.wiklund.disthist

import java.io.{File, PrintWriter}
import java.util.Locale

import scala.io.Source

import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.sql.SparkSession

import MergeEstimatorFunctions._
import Types._

object Compare {
  def write(path: String)(lines: Iterator[String]): Unit = {
    val out = new PrintWriter(new File(path))
    try lines.foreach(out.println) finally out.close()
  }

  def path[H](h: Histogram, prio: HistogramUtilityFunctions.PriorityFunction[H])(implicit ord: Ordering[H]): Iterator[String] = {
    val (steps, hs) = h.backtrackWithNodes(prio)
    val merged = Stream(BigInt(1)) #::: steps.map(_._2.lab)
    hs.zip(merged).zipWithIndex.iterator.map { case ((hk, m), k) =>
      // Locale.ROOT: a decimal point whatever the JVM's locale (a decimal comma would split the CSV columns)
      "%d,%s,%d,%.17g,%.17g".formatLocal(Locale.ROOT, k, m, hk.counts.vals.size, hk.logLik(), hk.looL2ErrorApprox())
    }
  }

  def main(args: Array[String]): Unit = {
    val Array(csv, loS, hiS, depthS, limitS, outdir) = args
    val spark = SparkSession.builder().master("local[1]").appName("rp-compare").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    val lo = loS.split(",").map(_.toDouble).toVector
    val hi = hiS.split(",").map(_.toDouble).toVector
    val points = Source.fromFile(csv).getLines().map(l => Vectors.dense(l.split(",").map(_.toDouble))).toVector
    val tree = WidestSplitTree(Rectangle(lo, hi))
    val counted = quickToLabeled(tree, depthS.toInt, spark.sparkContext.parallelize(points, 1))
    // mergeLeavesRDD assumes left-to-right sorted cells within each partition (the examples use
    // repartitionAndSortWithinPartitions); one partition, sorted
    val sorted = spark.sparkContext.parallelize(counted.collect.sortBy(_._1)(leftRightOrd), 1)
    val h = mergeLeavesHistogram(tree, sorted, limitS.toLong, 0)
    write(s"$outdir/leaves.csv")(h.counts.toIterable.iterator.map { case (l, c) => s"${l.lab},$c" })
    val n = h.totalCount
    val depth = depthS.toInt
    def start(l: NodeLabel): BigInt = l.lab << (depth - l.depth)
    write(s"$outdir/path_seb.csv")(path(h, (l: NodeLabel, c: Count, v: Volume) => (c, start(l), l.lab)))
    write(s"$outdir/path_spc.csv")(path(h, (l: NodeLabel, c: Count, v: Volume) => ((1 - (1.0 * c) / n) * v, start(l), l.lab)))
    write(s"$outdir/path_seb_plain.csv")(path(h, (l: NodeLabel, c: Count, v: Volume) => c))
    spark.stop()
  }
}
