package rpplay

import com.raquo.laminar.api.L.*
import org.scalajs.dom

import scala.concurrent.ExecutionContext.Implicits.global
import scala.concurrent.Future
import scala.util.{Failure, Success}

/** The playground: 2-D points generated in DuckDB-WASM, an rp_histogram of them (optionally rp_select'ed), drawn
  * as its leaves coloured by density, with the coarsening path beside it. Structure after duck-emeans'
  * playground (MIT).
  */
object Main:
  val ChartW = 420.0
  val ChartH = 260.0

  // Settings
  val dataset = Var(1)
  val nLog = Var(4.0)
  val depth = Var(20)
  val priority = Var("seb")
  val threshold = Var("10")
  val method = Var("loocv")
  val tau = Var("1.0")
  val showPoints = Var(true)
  val axes = Var("widest")
  val guard = Var("2")

  // State
  val ready = Var(false)
  val busy = Var(false)
  val status = Var("Loading DuckDB-WASM and the rp extension...")
  val leaves = Var(Seq.empty[LeafRow])
  val rule = Var(Map.empty[BigInt, Int])
  /** The data set's density as a raster (Truth), for the panel beside the histogram. */
  val truth = Var(Array.empty[Double])
  private val truthCache = scala.collection.mutable.Map.empty[String, Array[Double]]
  val points = Var(Array.empty[Double])
  val path = Var(Seq.empty[PathPoint])
  val shownLeaves = Var(Option.empty[Double])
  val summary = Var("")
  val script = Var("")
  // Scoring rows
  val scoreLog = Var(5.0)
  val scoreOn = Var("hist")
  val scoreResult = Var("")
  val scoreScript = Var("")
  /** The settings of the last run that finished, which built hist and shown: the scored rows come from its data
    * set. None while a run is under way or after one failed (its tables may be half rebuilt): no scoring then.
    */
  val lastRun = Var(Option.empty[Settings])
  private var session: Option[DuckSession] = None
  private var canvas: Option[dom.HTMLCanvasElement] = None
  private var truthCanvas: Option[dom.HTMLCanvasElement] = None

  def n: Int = math.round(math.pow(10, nLog.now())).toInt

  def settings: Settings =
    Settings(Datasets.all(dataset.now()), n, depth.now(), priority.now(),
      threshold.now().toDoubleOption.getOrElse(rpDefault(priority.now())), method.now(),
      tau.now().toDoubleOption.getOrElse(1.0), axes.now(), guard.now().toIntOption.getOrElse(1))

  /** rp's default threshold of a priority (NOTES.md, Decisions 2). */
  def rpDefault(p: String): Double = if p == "spc" then 0.001 else 10

  //===--------------------------------------------------------------------===//
  // Running
  //===--------------------------------------------------------------------===//

  private def rows[A](s: DuckSession, sql: String, f: scala.scalajs.js.Dynamic => A): Future[Seq[A]] =
    s.rows(sql).toFuture.map(_.toSeq.map(f))

  private def runOn(s: DuckSession, st: Settings): Future[Unit] =
    for
      _ <- s.exec(Sql.points(st)).toFuture
      _ <- s.exec(Sql.histogram(st)).toFuture
      _ <- Sql.selection(st).foldLeft(Future.unit)((f, q) => f.flatMap(_ => s.exec(q).toFuture))
      ls <- rows(s, Sql.leaves, Rows.leaf)
      rl <- rows(s, Sql.rule, Rows.ruleEntry)
      ps <- rows(s, Sql.path(st), Rows.pathPoint)
      xy <- rows(s, Sql.pointsXY, r => (Rows.num(r.x), Rows.num(r.y)))
      sm <- rows(s, Sql.summary, identity)
    yield
      leaves.set(ls)
      rule.set(rl.toMap)
      val tr = truthCache.getOrElseUpdate(st.dataset.name, Truth.raster(st.dataset.density))
      truth.set(tr)
      val dist = Truth.l1(Truth.histogram(ls, rl.toMap), tr)
      path.set(ps)
      points.set(xy.flatMap((x, y) => Seq(x, y)).toArray)
      val r = sm.head
      shownLeaves.set(Some(Rows.num(r.shown)))
      val cells =
        if st.axes == "data" then
          f"axis rule: ${Rows.num(r.moved)}%.0f of its cuts moved off the widest side (no cells are kept)"
        else f"${Rows.num(r.cells)}%.0f distinct depth-${st.depth} cells"
      summary.set(f"n = ${Rows.num(r.n)}%.0f in the unit square (${Rows.num(r.skipped)}%.0f outside, skipped); " +
        f"$cells; threshold tree ${Rows.num(r.leaves)}%.0f leaves; drawn: ${Rows.num(r.shown)}%.0f leaves" +
        (if st.method == "loocv" then "." else f" (least LOO-CV: ${Rows.num(r.loocv)}%.0f).") +
        f" L1 distance to the true density: $dist%.3f (0 is the same density, 2 disjoint).")

  def run(): Unit = session.foreach { s =>
    val st = settings
    st.problem match
      case Some(why) => status.set(why)
      case None => runChecked(s, st)
  }

  private def runChecked(s: DuckSession, st: Settings): Unit = {
    busy.set(true)
    lastRun.set(None)
    script.set(Sql.script(st))
    status.set("Running in DuckDB-WASM ...")
    val start = dom.window.performance.now()
    runOn(s, st).onComplete {
      case Success(_) =>
        lastRun.set(Some(st))
        status.set(f"Done in ${(dom.window.performance.now() - start) / 1000}%.2f s, in this browser.")
        busy.set(false)
        redraw()
      case Failure(e) =>
        status.set(s"Error: ${e.getMessage}")
        busy.set(false)
    }
  }

  def scoreRows: Int = math.round(math.pow(10, scoreLog.now())).toInt

  private def timed[A](f: => Future[A]): Future[(A, Double)] =
    val start = dom.window.performance.now()
    f.map(a => (a, (dom.window.performance.now() - start) / 1000))

  private def scoreWith(s: DuckSession, st: Settings, m: Int, table: String): Future[String] =
    for
      _ <- s.exec(Scoring.rows(st, m)).toFuture
      (j, tJoin) <- timed(rows(s, Scoring.joined(table), identity))
      (_, tVar) <- timed(s.exec(Scoring.setVariable(table)).toFuture)
      (c, tScan) <- timed(rows(s, Scoring.scan, identity))
    yield
      val (a, b) = (Rows.num(j.head.total), Rows.num(c.head.total))
      val same = math.abs(a - b) <= 1e-9 * math.max(1.0, math.abs(a))
      f"${Rows.num(c.head.rows)}%.0f rows: rp_density $tJoin%.2f s; rp_density_scan ${tVar + tScan}%.2f s " +
        f"(SET VARIABLE $tVar%.2f s, the scan $tScan%.2f s). Sums of the densities: $a%.6g and $b%.6g" +
        (if same then ", the same." else ", which differ: please report this.")

  def score(): Unit = for s <- session; st <- lastRun.now() do {
    val (m, table) = (scoreRows, scoreOn.now())
    busy.set(true)
    scoreScript.set(Scoring.script(st, m, table))
    scoreResult.set("Scoring ...")
    scoreWith(s, st, m, table).onComplete {
      case Success(r) => scoreResult.set(r); busy.set(false)
      case Failure(e) => scoreResult.set(s"Error: ${e.getMessage}"); busy.set(false)
    }
  }

  def redraw(): Unit =
    canvas.foreach(Draw.histogram(_, leaves.now(), rule.now(), points.now(), showPoints.now()))
    val ds = leaves.now().map(_.density)
    truthCanvas.foreach(c =>
      if ds.nonEmpty then Draw.raster(c, truth.now(), Truth.N, ds.min, ds.max) else Draw.raster(c, Array(), 0, 0, 0))

  //===--------------------------------------------------------------------===//
  // Controls
  //===--------------------------------------------------------------------===//

  private def slider(text: Signal[String], minV: Double, maxV: Double, stepV: Double, initial: Double,
                     onValue: Double => Unit): HtmlElement =
    label(span(child.text <-- text),
      input(typ := "range", minAttr := minV.toString, maxAttr := maxV.toString, stepAttr := stepV.toString,
        defaultValue := initial.toString, onInput.mapToValue.map(_.toDouble) --> (v => onValue(v))))

  private def choice(text: String, v: Var[String], options: Seq[(String, String)]): HtmlElement =
    label(span(text), select(onChange.mapToValue --> v,
      options.map((value_, name) => option(value := value_, selected := value_ == v.now(), name))))

  private def numberBox(text: String, v: Var[String]): HtmlElement =
    label(span(text), input(typ := "text", inputMode := "decimal", controlled(value <-- v, onInput.mapToValue --> v)))

  private def dataControls: HtmlElement =
    fieldSet(legend("Data"),
      label(span("Data set"), select(onChange.mapToValue.map(_.toInt) --> dataset,
        Datasets.all.zipWithIndex.map((d, i) => option(value := i.toString, selected := i == dataset.now(), d.name)))),
      slider(nLog.signal.map(v => f"n (points): ${math.round(math.pow(10, v))}%,d"), 3, 5, 0.05, nLog.now(), nLog.set),
      slider(depth.signal.map(d => s"D (maximal depth): $d"), 1, 40, 1, depth.now(), v => depth.set(v.toInt)),
    )

  private def treeControls: HtmlElement =
    fieldSet(legend("Histogram and selection"),
      label(span("Priority"), select(
        onChange.mapToValue --> { p => priority.set(p); threshold.set(Sql.number(rpDefault(p))) },
        option(value := "seb", "seb: split while count > threshold"),
        option(value := "spc", "spc: split while count > n/2 or (1 - c/n) vol > threshold"))),
      numberBox("Threshold", threshold),
      choice("Select", method, Seq("none" -> "none (the threshold tree)", "loocv" -> "least LOO-CV",
        "penalised" -> "greatest log-likelihood - leaves / tau",
        "mde" -> "minimum distance (MDE) on n/2 held-out points")),
      numberBox("tau", tau),
      choice("Axes", axes, Seq("widest" -> "widest: cut every node's first widest side",
        "data" -> "data: the axis whose halves differ most (an axis rule)")),
      choice("Guard (axes data)", guard, Seq("1" -> "1: sides stay equal (a choice only at square cells)",
        "2" -> "2: a side may be twice another", "3" -> "3: four times")),
    )

  private def pathChart: SvgElement =
    def line(pick: PathPoint => Double, colour: String) =
      svg.polyline(svg.fill := "none", svg.stroke := colour, svg.strokeWidth := "2",
        svg.points <-- path.signal.map(ps => Chart.polyline(ps, pick, ChartW, ChartH)))
    val marker = path.signal.combineWith(shownLeaves.signal).map {
      case (ps, Some(m)) if ps.nonEmpty =>
        val x = Chart.xOf(m, ps.map(_.nLeaves).min, ps.map(_.nLeaves).max, ChartW)
        f"M $x%.1f ${Chart.Margin}%.1f V ${ChartH - Chart.Margin}%.1f"
      case _ => ""
    }
    svg.svg(svg.cls := "chart", svg.viewBox := s"0 0 $ChartW $ChartH",
      svg.path(svg.stroke := "var(--muted)", svg.strokeDashArray := "4 3", svg.d <-- marker),
      line(_.loocv, "var(--loocv)"), line(_.pl, "var(--pl)"),
      svg.text(svg.x := (ChartW / 2).toString, svg.y := (ChartH - 6).toString, svg.textAnchor := "middle",
        svg.fill := "var(--muted)", "leaves (log scale)"))

  private def axesPart: HtmlElement =
    div(
      h2("Axis rules: letting the data choose where to cut"),
      p("By default rp cuts every node at the midpoint of its first widest side, so the axes take turns whatever " +
        "the data look like. With ", code("axes := 'data'"), " (SparkDensityTree's axis rule) each node that is " +
        "split is cut along the axis whose two halves hold the most different counts, so cuts go where the points " +
        "change. Try the staircase or the fine stripes: along x they hardly change, and with axes widest half " +
        "the cuts land on x, where there is little to find. The panel beside the histogram is the density the " +
        "points are drawn from, and the summary's L1 distance, the integral of |histogram - true density|, says " +
        "how close each setting comes: on the fine stripes with n = 10⁵ it is 0.40 with axes widest and 0.33 " +
        "with axes data, from 2,724 leaves instead of 6,714."),
      p("Two settings keep the rule from chasing noise. The ", b("guard"), " g admits an axis only if afterwards no " +
        "side is more than 2^g times another, so cells never become needles. The noise gate keeps the widest side " +
        "unless the better axis wins by more than chance would give (by default three standard deviations, ",
        code("noise := 9"), "). The histogram stores only the cuts the data moved, in its ", code("rule"),
        " field; the leaves above are drawn by replaying it."),
      p("An axis-rule histogram keeps no cells, so it cannot be stored as a blob or merged, and MDE, which " +
        "compares it with cells on the widest-side paving, refuses it. LOO-CV and penalised selection work as " +
        "before, and so does scoring below."),
    )

  private def scoringPart: HtmlElement =
    div(
      h2("Scoring rows: rp_density or rp_density_scan"),
      p("Scoring gives each row the density of the leaf it falls in, for example to flag rows in empty or sparse " +
        "regions as unusual. There are two ways to do it, with the same results."),
      p(code("rp_density(h, x)"), " is a scalar function, so the query joins the one-row histogram to the rows. " +
        "DuckDB's join copies that row again for every chunk of 2,048 rows. rp_density reads only the fields it " +
        "needs, which keeps the cells out of the copy, but the leaves are copied every time."),
      p(code("rp_density_scan((SELECT ... FROM rows), getvariable('h'))"), " is a table function. The rows " +
        "arrive as a table, and the histogram as a value set before the query runs (", code("SET VARIABLE"),
        "), so its tree is read and indexed once. The rows stream through and come out with a ", code("density"),
        " column added. A scalar subquery cannot take the variable's place: DuckDB allows one subquery per " +
        "table function, and the rows are it."),
      p("Use rp_density for a few rows or a small histogram, and rp_density_scan for many rows against a " +
        "histogram of many leaves. On a desktop, 10⁷ rows against 1.4 million leaves took 14 to 16 s with " +
        "rp_density and 4 s with rp_density_scan. The histograms here are small, so the gap is small too: with " +
        "n = 10⁵, D = 40 and threshold 1, 10⁶ rows against the threshold tree's 10⁵ leaves took 1.9 s and " +
        "1.3 s in Safari. Times in a browser vary from run to run, so score a few times. The variable holds the " +
        "whole histogram, cells included, so for a large one build it with ", code("keep_cells := false"),
        " or set ", code("struct_update(h, cells := NULL)"), "; rp_select keeps the cells."),
      div(cls := "settings",
        fieldSet(legend("Scoring"),
          slider(scoreLog.signal.map(v => f"Rows to score: ${math.round(math.pow(10, v))}%,d"), 3, 6, 0.1,
            scoreLog.now(), scoreLog.set),
          choice("Histogram", scoreOn, Seq("hist" -> "the threshold tree", "shown" -> "the one drawn")))),
      div(cls := "actions",
        button(typ := "button", cls := "primary",
          disabled <-- lastRun.signal.combineWith(busy.signal).map((l, b) => l.isEmpty || b), // before a run too
          "Score rows", onClick --> (_ => score()))),
      p(cls := "result", child.text <-- scoreResult.signal),
      pre(cls("empty") <-- scoreScript.signal.map(_.isEmpty), child.text <-- scoreScript.signal),
    )

  def app: HtmlElement =
    div(
      p(cls := "status", role := "status", child.text <-- status.signal),
      div(cls := "settings", dataControls, treeControls),
      div(cls := "actions",
        button(typ := "button", cls := "primary", disabled <-- ready.signal.combineWith(busy.signal).map((r, b) => !r || b),
          "Run", onClick --> (_ => run())),
        label(cls := "check", input(typ := "checkbox", defaultChecked := true,
          onInput.mapToChecked --> { v => showPoints.set(v); redraw() }), span("Show points"))),
      div(cls := "plots",
        div(h3("Leaves, coloured by density (log scale)"),
          canvasTag(cls := "plot", aria.label := "The histogram's leaves in the unit square, coloured by density",
            onMountCallback { ctx => canvas = Some(ctx.thisNode.ref); redraw() })),
        div(h3("The distribution the points are drawn from"),
          canvasTag(cls := "plot", aria.label := "The data set's true density in the unit square, on the same colours",
            onMountCallback { ctx => truthCanvas = Some(ctx.thisNode.ref); redraw() }),
          p(cls := "readout", "The exact density, on the histogram's colour scale; blank where it is below the " +
            "histogram's least density.")),
        div(h3("Coarsening path"), pathChart,
          p(cls := "readout", span(cls := "loocv", "LOO-CV score"), " (lower is better) and ",
            span(cls := "pl", "log-likelihood - leaves / tau"), " (higher is better), each on its own scale; " +
            "the dashed line is the histogram drawn."))),
      p(cls := "result", child.text <-- summary.signal),
      axesPart,
      h2("The SQL"),
      p("Everything above is these statements, run by DuckDB-WASM with the rp extension:"),
      pre(cls("empty") <-- script.signal.map(_.isEmpty), child.text <-- script.signal),
      scoringPart,
    )

  def start(): Unit =
    render(dom.document.getElementById("app"), app)
    dom.window.addEventListener("resize", (_: dom.Event) => redraw())
    RpDuck.start("rp.duckdb_extension.wasm").toFuture.onComplete {
      case Success(s) =>
        session = Some(s)
        ready.set(true)
        status.set(s"DuckDB ${s.version} with rp, running in this browser.")
        run()
      case Failure(e) =>
        status.set(s"The playground cannot run: ${e.getMessage}")
    }

  def main(args: Array[String]): Unit =
    if dom.document.readyState == dom.DocumentReadyState.loading then
      dom.document.addEventListener("DOMContentLoaded", (_: dom.Event) => start())
    else start()
