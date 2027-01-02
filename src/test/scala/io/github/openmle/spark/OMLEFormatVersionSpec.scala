package io.github.openmle.spark

import io.github.openmle.runtime.Model
import org.apache.spark.sql.SparkSession
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Paths}

/**
 * The format version and the load warnings. Every version here is computed
 * from the one the runtime reads, so a format bump needs no edit in this file.
 */
class OMLEFormatVersionSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private val Semver = """(\d+)\.(\d+)\.(\d+)""".r

  override def beforeAll(): Unit = {
    spark = SparkSession.builder().master("local[2]").appName("OMLEFormatVersionSpec").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
  }

  override def afterAll(): Unit = if (spark != null) spark.stop()

  /** The label fixture, its declared format version replaced in place. */
  private def declaring(version: String): File = {
    val in = getClass.getResourceAsStream("/test_model_label.omle")
    val data = try in.readAllBytes() finally in.close()
    // format_version is the first string field of the first message, so its
    // value is the first MAJOR.MINOR.PATCH in the file.
    val m = Semver.findFirstMatchIn(new String(data, StandardCharsets.ISO_8859_1))
      .getOrElse(fail("fixture declares no format version"))
    assume(m.matched.length == version.length, "in-place patch needs a version of the same length")
    System.arraycopy(version.getBytes(StandardCharsets.ISO_8859_1), 0, data, m.start, version.length)
    val f = File.createTempFile("omle", ".omle")
    f.deleteOnExit()
    Files.write(f.toPath, data)
    f
  }

  test("formatVersion is the runtime's") {
    assert(OMLEModel.formatVersion == Model.formatVersion())
    assert(Semver.pattern.matcher(OMLEModel.formatVersion).matches())
  }

  test("formatVersion is the one omle.proto states") {
    val proto = Paths.get("..", "omle", "protobuf", "omle.proto")
    assume(Files.exists(proto), "omle.proto not checked out alongside")
    val stated = """(?m)^// Format version: (\S+)$""".r
      .findFirstMatchIn(new String(Files.readAllBytes(proto), StandardCharsets.UTF_8))
      .map(_.group(1))
    assert(stated.contains(OMLEModel.formatVersion))
  }

  test("a model at the current version loads without warnings") {
    val t = OMLEModel.loadFile(declaring(OMLEModel.formatVersion).getPath)
    assert(t.getLoadWarnings.isEmpty)
  }

  test("an older minor back to 0.8 loads without warnings") {
    val Semver(major, minor, _) = OMLEModel.formatVersion
    assume(major == "0", "pins the pre-1.0 floor")
    for (m <- 8 until minor.toInt) {
      val t = OMLEModel.loadFile(declaring(s"$major.$m.3").getPath)
      assert(t.getLoadWarnings.isEmpty)
    }
  }

  test("a newer minor loads with a warning") {
    val Semver(major, minor, _) = OMLEModel.formatVersion
    val v = s"$major.${minor.toInt + 1}.0"
    val t = OMLEModel.loadFile(declaring(v).getPath)
    assert(t.getLoadWarnings.exists(_.contains(v)), t.getLoadWarnings.mkString("; "))
  }

  test("an older minor than 0.8, or another major, is refused") {
    // It may number or store its fields differently (before 0.8, expressions
    // were trees): decoding it could drop values or misplace them without an
    // error.
    val Semver(major, minor, _) = OMLEModel.formatVersion
    assume(major == "0", "pins the pre-1.0 floor")
    val others = (0 until 8).map(m => s"$major.$m.0") :+ s"${major.toInt + 1}.0.0"
    for (v <- others) {
      val e = intercept[Exception](OMLEModel.loadFile(declaring(v).getPath))
      assert(e.getMessage.contains(v), e.getMessage)
      assert(e.getMessage.contains(s"$major.$minor.x"), e.getMessage)
    }
  }
}
