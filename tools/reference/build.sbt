// Build for `make compare_reference`: the SparksInTheDark sources (checked out by compare.py into
// build/reference/sitd, pinned) plus Compare.scala, with the reference's own Scala and Spark versions.
// Spark 3.1 on Java 17 needs the module system opened up.
name := "rp-compare-reference"
scalaVersion := "2.12.15"
Compile / unmanagedSourceDirectories := Seq(
  baseDirectory.value / "sitd" / "src" / "main" / "scala",
  baseDirectory.value / "driver"
)
libraryDependencies += "org.apache.spark" %% "spark-sql" % "3.1.2"
libraryDependencies += "org.apache.spark" %% "spark-mllib" % "3.1.2"
libraryDependencies += "org.apache.commons" % "commons-rng-simple" % "1.5"
libraryDependencies += "org.apache.commons" % "commons-rng-sampling" % "1.5"
run / fork := true
// the forked JVM runs in this directory: compare.py passes paths relative to it
run / baseDirectory := baseDirectory.value
run / javaOptions ++= Seq(
  "--add-opens=java.base/java.lang=ALL-UNNAMED", "--add-opens=java.base/java.lang.invoke=ALL-UNNAMED",
  "--add-opens=java.base/java.nio=ALL-UNNAMED", "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED",
  "--add-opens=java.base/java.util=ALL-UNNAMED", "--add-opens=java.base/java.io=ALL-UNNAMED",
  "--add-opens=java.base/sun.security.action=ALL-UNNAMED", "--add-opens=java.base/java.net=ALL-UNNAMED",
  "-Xmx2g"
)
