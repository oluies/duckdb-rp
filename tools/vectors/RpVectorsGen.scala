package l1mde.refined

import java.io.PrintWriter
import scala.util.Random
import org.scalatest.FunSuite

/** For rp (duckdb-rp): Selection.search on random cases, written as plain text for rp's core test to replay
  * (test/core/data/mde_exact_vectors.txt, TestMdeExactVectors). LeastCount, P (not atomic), no floor, xi 0.1,
  * eps0 0.001, Dbar = dbarFor(states, phin); the case generator is SelectionExactSpec's randomCase.
  *
  * To regenerate: copy this file into a SparkDensityTree v0.2.0 checkout (81bd27c) at
  * src/test/scala/l1mde/refined/, and with JDK 17 (Scala 2.12 does not build on newer JDKs) run
  *   RP_VECTORS_OUT=/path/to/rp/test/core/data/mde_exact_vectors.txt sbt -batch "testOnly l1mde.refined.RpVectorsGen"
  * Not part of upstream and not built by rp. */
class RpVectorsGen extends FunSuite {
  private def randomCase(r: Random, d: Int): (Vector[(BigInt, Long)], Map[BigInt, Long], Long, Long) = {
    def label(x: Double): BigInt = (BigInt(1) << d) + BigInt(math.floor(x * (1 << d)).toLong)
    def draw(): Double = { val u = r.nextDouble(); if (r.nextBoolean()) u * u else u }
    val nTr = 200 + r.nextInt(2000)
    val nVa = 50 + r.nextInt(800)
    val atoms = Vector.fill(nTr)(label(draw())).groupBy(identity).map { case (v, a) => (v, a.length.toLong) }.toVector.sortBy(_._1)
    val stored = MergeWalk.walk(atoms.iterator, math.ceil(math.sqrt(nTr.toDouble)).toLong, 0).outputs.toVector
    val loc = new Selection.LabelLocator(stored.map(_._1))
    val kappa = Vector.fill(nVa)(loc.locate(label(draw()))).groupBy(identity).map { case (v, a) => (v, a.length.toLong) }
    (stored, kappa, nTr.toLong, nVa.toLong)
  }

  test("write rp's mde_exact vectors") {
    val out = new PrintWriter(sys.env.getOrElse("RP_VECTORS_OUT", "/tmp/rp_mde_exact_vectors.txt"))
    val r = new Random(20261231L)
    out.println("# Selection.search (SparkDensityTree v0.2.0 81bd27c, l1mde/refined): LeastCount, P, no floor, xi 0.1, eps0 0.001, Dbar = dbarFor(states, phin)")
    for (c <- 1 to 200) {
      val d = 6 + r.nextInt(5)
      val (stored, kappa, nPrime, phin) = randomCase(r, d)
      val k = 2 + r.nextInt(15)
      val path = Backtrack.steps(stored, Backtrack.LeastCount, chainsAtomic = false)
      val dbar = Selection.dbarFor(path.steps.length + 1, phin)
      val res = Selection.search(stored, kappa, nPrime, phin, d, Backtrack.LeastCount, k, 0.1, 0.001, dbar, false, fast = false)
      val state = Backtrack.stateLeaves(stored, path, res.thetaHat).toVector.sortBy(_._1)
      out.println(s"case $c d $d nprime $nPrime phin $phin k $k dbar ${java.lang.Double.doubleToRawLongBits(dbar)} steps ${path.steps.length} theta ${res.thetaHat} rounds ${res.rounds} u ${res.u.mkString(",")}")
      out.println("stored " + stored.map { case (l, n) => s"$l:$n" }.mkString(" "))
      out.println("kappa " + kappa.toVector.sortBy(_._1).map { case (l, n) => s"$l:$n" }.mkString(" "))
      out.println("chosen " + state.map { case (l, n) => s"$l:$n" }.mkString(" "))
    }
    out.close()
  }
}
