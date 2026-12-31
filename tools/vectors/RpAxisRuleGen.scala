package l1mde.refined

import java.io.PrintWriter
import scala.util.Random
import org.scalatest.FunSuite

/** For rp (duckdb-rp): AxisRule.fitLocal on random point sets in [0, 1)^d, written as plain text for rp's core test to
  * replay (test/core/data/axis_rule_vectors.txt). Some axes concentrated, the rest uniform noise, so the data move
  * cuts off rho_0. Each case: its parameters, each point's cell index along every axis at depth bisections (rp
  * places a point at the index's cell centre), every rule entry (node, axis) and the leaf counts (each point walked
  * down the entries). TestAxisRuleVectors replays them.
  *
  * To regenerate: copy this file into a SparkDensityTree v0.2.0 checkout (81bd27c) at
  * src/test/scala/l1mde/refined/, and with JDK 17 (Scala 2.12 does not build on newer JDKs) run
  *   RP_VECTORS_OUT=/path/to/rp/test/core/data/axis_rule_vectors.txt sbt -batch "testOnly l1mde.refined.RpAxisRuleGen"
  * Not part of upstream and not built by rp. */
class RpAxisRuleGen extends FunSuite {
  test("write rp's axis-rule vectors") {
    val out = new PrintWriter(sys.env.getOrElse("RP_VECTORS_OUT", "/tmp/rp_axis_rule_vectors.txt"))
    val r = new Random(20261231L)
    out.println("# AxisRule.fitLocal (SparkDensityTree v0.2.0 81bd27c, l1mde/refined) on [0, 1)^d")
    for (c <- 1 to 60) {
      val d = Seq(2, 3, 4, 6)(r.nextInt(4))
      val depth = 8 + r.nextInt(17)
      val cap = Seq(5L, 10L, 30L)(r.nextInt(3))
      val g = 1 + r.nextInt(2)
      val z2 = Seq(0L, 9L)(r.nextInt(2))
      val n = 200 + r.nextInt(600)
      val signal = (0 until d).map(_ => r.nextDouble() < 0.4) // concentrated axes; the others uniform noise
      val centre = Array.fill(d)(0.2 + 0.6 * r.nextDouble())
      val points = Vector.fill(n) {
        Array.tabulate(d) { j =>
          if (signal(j)) math.min(math.max(centre(j) + 0.03 * r.nextGaussian(), 0.0), 0.999999) else r.nextDouble()
        }
      }
      val hi = Array.fill(d)(0.75)
      val root = ExactRootBox.fromHull(Array.fill(d)(0.0), hi) // [0, 1)^d
      val lab = RuleTree.empty(root).labeller(depth)
      val idx = points.flatMap(x => lab.indices(x))
      val rule = AxisRule.fitLocal(idx, root, cap, depth, g, z2)
      val entries = rule.entries
      // each point to its leaf: down the entries from the root, reading the bit of the entry's axis at its next cut
      val leaves = idx.map { ix =>
        var v = BigInt(1)
        val cuts = new Array[Int](d)
        while (entries.contains(v)) {
          val j = entries(v)
          val bit = depth - 1 - cuts(j)
          v = (v << 1) + (if (ix(j).testBit(bit)) 1 else 0)
          cuts(j) += 1
        }
        v
      }.groupBy(identity).map { case (v, s) => (v, s.length) }.toVector.sortBy(_._1)
      out.println(s"case $c d $d depth $depth cap $cap g $g z2 $z2 n $n")
      out.println("indices " + idx.map(_.mkString(",")).mkString(" ")) // each point's index along every axis at depth bisections
      out.println("entries " + entries.toVector.sortBy(_._1).map { case (v, j) => s"$v:$j" }.mkString(" "))
      out.println("leaves " + leaves.map { case (v, k) => s"$v:$k" }.mkString(" "))
    }
    out.close()
  }
}
