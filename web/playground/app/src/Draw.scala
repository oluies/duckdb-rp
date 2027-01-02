package rpplay

import org.scalajs.dom

/** The histogram panel: leaves as rectangles coloured by density (Geometry.rect, Colour), points on top.
  * Colours that are not data come from the page's CSS tokens, so light and dark mode follow the stylesheet.
  */
object Draw:
  /** At most this many points are drawn; the rest only make the panel slower. */
  val MaxDrawnPoints = 20000
  private val Lo = Vector(0.0, 0.0)
  private val Hi = Vector(1.0, 1.0)

  def token(name: String): String =
    dom.window.getComputedStyle(dom.document.documentElement).getPropertyValue(name).trim

  def histogram(canvas: dom.HTMLCanvasElement, leaves: Seq[LeafRow], rule: Map[BigInt, Int], xy: Array[Double],
                showPoints: Boolean): Unit =
    val size = math.max(1.0, canvas.clientWidth * dom.window.devicePixelRatio)
    canvas.width = size.toInt
    canvas.height = size.toInt
    val ctx = canvas.getContext("2d").asInstanceOf[dom.CanvasRenderingContext2D]
    ctx.clearRect(0, 0, size, size)
    drawLeaves(ctx, leaves, rule, size)
    if showPoints then drawPoints(ctx, xy, size)

  private def drawLeaves(ctx: dom.CanvasRenderingContext2D, leaves: Seq[LeafRow], rule: Map[BigInt, Int],
                         size: Double): Unit =
    if leaves.nonEmpty then
      val (lo, hi) = (leaves.map(_.density).min, leaves.map(_.density).max)
      ctx.strokeStyle = token("--line")
      ctx.lineWidth = math.max(0.5, size / 900)
      for leaf <- leaves do
        val r = Geometry.rect(leaf.label, Lo, Hi, rule)
        val (x, y, w, h) = (r.x0 * size, (1 - r.y1) * size, r.width * size, r.height * size)
        ctx.fillStyle = Colour.ramp(Colour.position(leaf.density, lo, hi))
        ctx.fillRect(x, y, w, h)
        if w > 3 && h > 3 then ctx.strokeRect(x, y, w, h)

  private def drawPoints(ctx: dom.CanvasRenderingContext2D, xy: Array[Double], size: Double): Unit =
    val n = xy.length / 2
    val stride = math.max(1, n / MaxDrawnPoints)
    val r = math.max(1.0, size / 500)
    ctx.fillStyle = token("--points")
    var i = 0
    while i < n do
      ctx.fillRect(xy(2 * i) * size - r / 2, (1 - xy(2 * i + 1)) * size - r / 2, r, r)
      i += stride
