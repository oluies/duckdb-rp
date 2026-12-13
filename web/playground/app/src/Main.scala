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

  // State
  val ready = Var(false)
  val busy = Var(false)
  val status = Var("Loading DuckDB-WASM and the rp extension...")
  val leaves = Var(Seq.empty[LeafRow])
  val points = Var(Array.empty[Double])
  val path = Var(Seq.empty[PathPoint])
  val shownLeaves = Var(Option.empty[Double])
  val summary = Var("")
  val script = Var("")
  private var session: Option[DuckSession] = None
  private var canvas: Option[dom.HTMLCanvasElement] = None

  def n: Int = math.round(math.pow(10, nLog.now())).toInt

  def settings: Settings =
    Settings(Datasets.all(dataset.now()), n, depth.now(), priority.now(),
      threshold.now().toDoubleOption.getOrElse(rpDefault(priority.now())), method.now(),
      tau.now().toDoubleOption.getOrElse(1.0))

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
      _ <- s.exec(Sql.shown(st)).toFuture
      ls <- rows(s, Sql.leaves, Rows.leaf)
      ps <- rows(s, Sql.path(st), Rows.pathPoint)
      xy <- rows(s, Sql.pointsXY, r => (Rows.num(r.x), Rows.num(r.y)))
      sm <- rows(s, Sql.summary, identity)
    yield
      leaves.set(ls)
      path.set(ps)
      points.set(xy.flatMap((x, y) => Seq(x, y)).toArray)
      val r = sm.head
      shownLeaves.set(Some(Rows.num(r.shown)))
      summary.set(f"n = ${Rows.num(r.n)}%.0f in the unit square (${Rows.num(r.skipped)}%.0f outside, skipped); " +
        f"${Rows.num(r.cells)}%.0f distinct depth-${st.depth} cells; threshold tree ${Rows.num(r.leaves)}%.0f leaves; " +
        f"drawn: ${Rows.num(r.shown)}%.0f leaves.")

  def run(): Unit = session.foreach { s =>
    val st = settings
    busy.set(true)
    script.set(Sql.script(st))
    status.set("Running in DuckDB-WASM ...")
    val start = dom.window.performance.now()
    runOn(s, st).onComplete {
      case Success(_) =>
        status.set(f"Done in ${(dom.window.performance.now() - start) / 1000}%.2f s, in this browser.")
        busy.set(false)
        redraw()
      case Failure(e) =>
        status.set(s"Error: ${e.getMessage}")
        busy.set(false)
    }
  }

  def redraw(): Unit = canvas.foreach(Draw.histogram(_, leaves.now(), points.now(), showPoints.now()))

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
        "penalised" -> "greatest log-likelihood - leaves / tau")),
      numberBox("tau", tau),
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
        div(h3("Coarsening path"), pathChart,
          p(cls := "readout", span(cls := "loocv", "LOO-CV score"), " (lower is better) and ",
            span(cls := "pl", "log-likelihood - leaves / tau"), " (higher is better), each on its own scale; " +
            "the dashed line is the histogram drawn."))),
      p(cls := "result", child.text <-- summary.signal),
      h2("The SQL"),
      p("Everything above is these statements, run by DuckDB-WASM with the rp extension:"),
      pre(cls("empty") <-- script.signal.map(_.isEmpty), child.text <-- script.signal),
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
