package rpplay

import utest.*

/** The playground's pure parts. Expected labels come from the extension's SQL tests (test/sql/rp_cell.test). */
object PlaygroundTests extends TestSuite:
  private val Lo2 = Vector(0.0, 0.0)
  private val Hi2 = Vector(2.0, 1.0)

  val tests = Tests {
    test("split order: first widest, ties to the lowest index") {
      // widths (2, 1): axis 0 (-> 1, 1), tie -> 0 (-> .5, 1), axis 1 (-> .5, .5), tie -> 0
      assert(Geometry.splitOrder(Lo2, Hi2, 4) == Vector(0, 0, 1, 0))
      assert(Geometry.splitOrder(Vector(0.0, 0.0, 0.0), Vector(1.0, 1.0, 1.0), 5) == Vector(0, 1, 2, 0, 1))
    }

    test("cellOf reproduces rp_cell, the midpoint going right") {
      def cell(x: Double*) = Geometry.cellOf(x.toVector, Lo2, Hi2, 3)
      assert(cell(1, 0.5) == Some(BigInt(13)))
      assert(cell(0.3, 0.9) == Some(BigInt(9)))
      assert(cell(2, 1) == Some(BigInt(15)))
      assert(cell(0, 0) == Some(BigInt(8)))
      assert(cell(2.1, 0).isEmpty)
      val unit = (x: Double, d: Int) => Geometry.cellOf(Vector(x), Vector(0.0), Vector(1.0), d)
      assert(unit(0.5, 1) == Some(BigInt(3)) && unit(0.25, 2) == Some(BigInt(5)) && unit(0.5, 2) == Some(BigInt(6)))
    }

    test("the rectangle of label 13 in [0,2] x [0,1] at depth 3") {
      // (1, 0.5) -> 13 = 0b1101: right on x (x >= 1), left on x (< 1.5), right on y (>= .5)
      val r = Geometry.rect(BigInt(13), Lo2, Hi2)
      assert(r == Rect(1.0, 1.5, 0.5, 1.0))
      assert(Geometry.rect(BigInt(1), Lo2, Hi2) == Rect(0, 2, 0, 1))
    }

    test("every point lies in the rectangle of its own cell") {
      val pts = for i <- 0 until 200 yield Vector((i * 37 % 200) / 100.0, (i * 53 % 100) / 100.0)
      for x <- pts; d <- Seq(1, 5, 12) do
        val r = Geometry.rect(Geometry.cellOf(x, Lo2, Hi2, d).get, Lo2, Hi2)
        assert(x(0) >= r.x0 && x(0) <= r.x1 && x(1) >= r.y0 && x(1) <= r.y1)
        assert(math.abs(r.width * r.height - 2.0 / (1 << d)) < 1e-12)
    }

    test("an axis rule moves a node's cut; the others take their own box's first widest side") {
      val (lo, hi) = (Vector(0.0, 0.0), Vector(1.0, 1.0))
      val rootOnY = Map(BigInt(1) -> 1)
      // without a rule the root of the unit square is cut on x; with {1 -> 1} on y
      assert(Geometry.rect(BigInt(2), lo, hi) == Rect(0, 0.5, 0, 1))
      assert(Geometry.rect(BigInt(2), lo, hi, rootOnY) == Rect(0, 1, 0, 0.5))
      assert(Geometry.rect(BigInt(3), lo, hi, rootOnY) == Rect(0, 1, 0.5, 1))
      // below the moved root the box is 1 x 0.5: its first widest side is x
      assert(Geometry.rect(BigInt(4), lo, hi, rootOnY) == Rect(0, 0.5, 0, 0.5))
      assert(Geometry.rect(BigInt(7), lo, hi, rootOnY) == Rect(0.5, 1, 0.5, 1))
      // an empty rule is the widest-side paving at every depth
      for l <- 1 until 64 do assert(Geometry.rect(BigInt(l), Lo2, Hi2, Map.empty) == Geometry.rect(BigInt(l), Lo2, Hi2))
      // the leaves under a rule still tile the square: 4, 5 and 3 (areas 1/4, 1/4, 1/2)
      val area = Seq(4, 5, 3).map(l => { val r = Geometry.rect(BigInt(l), lo, hi, rootOnY); r.width * r.height }).sum
      assert(math.abs(area - 1.0) < 1e-12)
    }

    test("axes := 'data' in the SQL, and the settings rp refuses") {
      val s = Settings(Datasets.stripes, 1000, 20, "seb", 10, "loocv", 1.0, axes = "data", guard = 2)
      assert(Sql.histogram(s).endsWith("threshold := 10.0, axes := 'data', guard := 2) AS h FROM pts"))
      assert(!Sql.histogram(s.copy(axes = "widest")).contains("axes"))
      assert(s.problem.isEmpty && s.copy(axes = "widest", method = "mde").problem.isEmpty)
      assert(s.copy(priority = "spc").problem.exists(_.contains("priority seb")))
      assert(s.copy(method = "mde").problem.exists(_.contains("MDE")))
      assert(Sql.rule.contains("unnest(shown.h.rule)"))
      assert(Datasets.all.map(_.name).exists(_.startsWith("Staircase")) && Datasets.all.contains(Datasets.stripes))
    }

    test("each data set's true density integrates to about 1 over the unit square") {
      for d <- Datasets.all do
        val m = Truth.mass(Truth.raster(d.density, 256))
        assert(m > 0.97 && m < 1.01) // the Gaussian tails outside the square are lost
    }

    test("the histogram raster follows the rule, and L1 measures the distance") {
      val n = 64
      val uniform = Truth.raster(Datasets.uniform.density, n)
      val root = Seq(LeafRow(BigInt(1), 0, 10, 1.0, 1.0))
      assert(Truth.l1(Truth.histogram(root, Map.empty, n), uniform) < 1e-12)
      // the root cut on y: density 1.5 below y = 1/2 and 0.5 above (rows of the top half come first)
      val halves = Seq(LeafRow(BigInt(2), 1, 3, 0.5, 1.5), LeafRow(BigInt(3), 1, 1, 0.5, 0.5))
      val h = Truth.histogram(halves, Map(BigInt(1) -> 1), n)
      assert(h(0) == 0.5 && h(n * n - 1) == 1.5 && math.abs(Truth.mass(h) - 1.0) < 1e-12)
      assert(math.abs(Truth.l1(h, uniform) - 0.5) < 1e-12) // |1.5 - 1| / 2 + |0.5 - 1| / 2
      // the same leaves under no rule are cut on x instead
      val v = Truth.histogram(halves, Map.empty, n)
      assert(v(0) == 1.5 && v(n - 1) == 0.5)
    }

    test("colour scale") {
      assert(Colour.ramp(0) == "rgb(68, 1, 84)" && Colour.ramp(1) == "rgb(253, 231, 37)")
      assert(Colour.ramp(-3) == Colour.ramp(0) && Colour.ramp(Double.NaN) == Colour.ramp(0))
      assert(Colour.position(10, 1, 100) == 0.5)
      assert(Colour.position(5, 5, 5) == 0.0)
      assert(Colour.rgb(0) == (68, 1, 84) && Colour.ramp(0.5) == { val (r, g, b) = Colour.rgb(0.5); s"rgb($r, $g, $b)" })
    }

    test("SQL uses rp's named parameters and the unit square") {
      val s = Settings(Datasets.mixture, 1000, 20, "spc", 0.001, "penalised", 2.5)
      assert(Sql.histogram(s).contains("rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 20, priority := 'spc', threshold := 0.001)"))
      assert(Sql.shown(s).contains("rp_select(h, method := 'penalised', tau := 2.5)"))
      assert(Sql.shown(s.copy(method = "none")) == "CREATE OR REPLACE TABLE shown AS SELECT h FROM hist")
      assert(Sql.path(s).contains("rp_coarsening_path((SELECT h FROM hist), tau := 2.5)"))
      assert(Sql.histogram(s.copy(priority = "seb", threshold = 10)).contains("threshold := 10.0"))
      assert(Sql.points(s).contains("FROM range(1000) r(i)"))
      assert(Sql.script(s).split(";\n").length == 5)
      val m = s.copy(method = "mde")
      assert(Sql.selection(m).length == 3 && Sql.selection(s).length == 1)
      assert(Sql.selection(m).head.contains(s"FROM range(${Sql.ValOffset}, ${Sql.ValOffset + 500}) r(i)"))
      assert(Sql.shown(m).contains("rp_select(h, method := 'mde', validation := (SELECT h FROM vhist))"))
      assert(Sql.script(m).split(";\n").length == 7)
    }

    test("scoring SQL: rp_density through a join, rp_density_scan with a variable") {
      val s = Settings(Datasets.uniform, 1000, 20, "seb", 10, "loocv", 1.0)
      assert(Scoring.rows(s, 5000).contains(s"FROM range(${Scoring.Offset}, ${Scoring.Offset + 5000}) r(i)"))
      assert(Scoring.joined("hist") == "SELECT count(*) AS rows, sum(rp_density(h, x)) AS total FROM score, hist")
      assert(Scoring.setVariable("shown") == "SET VARIABLE rp_h = (SELECT h FROM shown)")
      assert(Scoring.scan.contains("rp_density_scan((SELECT id, x FROM score), getvariable('rp_h'))"))
      val lines = Scoring.script(s, 5000, "hist").split("\n")
      assert(lines.length == 6 && lines.count(_.startsWith("--")) == 2 && lines.filterNot(_.startsWith("--")).forall(_.endsWith(";")))
    }

    test("chart geometry") {
      val ps = Seq(PathPoint(1, -1, 0), PathPoint(10, -2, 5), PathPoint(100, Double.NaN, 3))
      val loocv = Chart.polyline(ps, _.loocv, 400, 200).split(" ")
      assert(loocv.length == 2) // the NaN point is left out
      assert(loocv(0) == f"${Chart.Margin}%.1f,${Chart.Margin}%.1f") // n = 1 at the left; -1, the largest, at the top
      assert(Chart.xOf(10, 1, 100, 400) == 200.0)
      assert(Chart.yOf(5, 0, 5, 200) == Chart.Margin)
    }
  }
