package rpplay

import scala.scalajs.js
import scala.scalajs.js.annotation.JSGlobal

/** Facade for window.RpDuck, set by ../playground-bridge.js (an ES module that runs before this script). */
@js.native
@JSGlobal("RpDuck")
object RpDuck extends js.Object:
  def start(extensionUrl: String): js.Promise[DuckSession] = js.native

@js.native
trait DuckSession extends js.Object:
  val version: String = js.native
  def exec(sql: String): js.Promise[Unit] = js.native
  def rows(sql: String): js.Promise[js.Array[js.Dynamic]] = js.native

/** A leaf as rp_leaves returns it. */
final case class LeafRow(label: BigInt, depth: Int, count: Long, volume: Double, density: Double)

object Rows:
  def num(v: js.Dynamic): Double = if v == null || js.isUndefined(v) then Double.NaN else v.asInstanceOf[Double]

  def leaf(r: js.Dynamic): LeafRow =
    LeafRow(BigInt(r.label.asInstanceOf[String]), num(r.depth).toInt, num(r.count).toLong, num(r.volume),
      num(r.density))

  /** An entry of the axis rule: a node and the axis it is cut along. */
  def ruleEntry(r: js.Dynamic): (BigInt, Int) = (BigInt(r.label.asInstanceOf[String]), num(r.axis).toInt)

  def pathPoint(r: js.Dynamic): PathPoint = PathPoint(num(r.n_leaves), num(r.loocv), num(r.pl))
