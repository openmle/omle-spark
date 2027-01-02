package io.github.openmle.spark

import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.types._
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import java.io.{File, FileOutputStream}
import java.nio.file.Files
import java.time.{Instant, LocalDate}

/**
 * DateType and TimestampType columns feed a model's DATE and TIMESTAMP inputs
 * as the days and milliseconds the format stores, whichever Java types Spark
 * hands them over as (java.sql.Date / Timestamp, or LocalDate / Instant with
 * spark.sql.datetime.java8API.enabled).
 *
 * Fixture: test_model_dates.omle, written by scripts/gen_date_fixture.py: converted
 * by omle-convert (time_zone="UTC")
 * from a Spark SQLTransformer,
 *   SELECT *, YEAR(d) * 10000 + DATEDIFF(TO_DATE(t), d) * 100 + HOUR(t) AS o,
 * with d a DATE input and t a TIMESTAMP one.
 */
class OMLEDatesSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private var file:  File         = _

  override def beforeAll(): Unit = {
    spark = SparkSession.builder()
      .master("local[2]")
      .appName("OMLEDatesSpec")
      .config("spark.sql.session.timeZone", "UTC")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    val in = getClass.getResourceAsStream("/test_model_dates.omle")
    file = Files.createTempFile("dates_", ".omle").toFile
    val out = new FileOutputStream(file)
    try in.transferTo(out) finally { out.close(); in.close() }
  }

  override def afterAll(): Unit = {
    if (file != null) file.delete()
    if (spark != null) spark.stop()
  }

  private val Schema = StructType(Seq(StructField("d", DateType), StructField("t", TimestampType)))
  // o = YEAR(d) * 10000 + DATEDIFF(TO_DATE(t), d) * 100 + HOUR(t), in UTC
  private val Expected = Seq(20240105.0, 19690023.0, Double.NaN)

  private def predictions(rows: Seq[Row]): Seq[Double] = {
    val df = spark.createDataFrame(spark.sparkContext.parallelize(rows, 1), Schema)
    OMLEModel.loadFile(file.getPath).transform(df).select("prediction").collect()
      .map(_.getDouble(0)).toSeq
  }

  private def check(got: Seq[Double]): Unit =
    got.zip(Expected).foreach { case (g, e) =>
      assert((g.isNaN && e.isNaN) || g == e, s"$g != $e")
    }

  test("java.sql.Date and Timestamp values") {
    check(predictions(Seq(
      Row(java.sql.Date.valueOf(LocalDate.of(2024, 2, 29)),
          java.sql.Timestamp.from(Instant.parse("2024-03-01T05:30:00Z"))),
      // one day before the epoch, and an instant 0.5 ms before midnight:
      // rounded down, it is still 23:59:59.999 of 1969-12-31
      Row(java.sql.Date.valueOf(LocalDate.of(1969, 12, 31)),
          java.sql.Timestamp.from(Instant.parse("1970-01-01T00:00:00Z").minusNanos(500000))),
      Row(null, null))))
  }

  test("LocalDate and Instant values (the Java 8 time API)") {
    val old = spark.conf.get("spark.sql.datetime.java8API.enabled")
    spark.conf.set("spark.sql.datetime.java8API.enabled", "true")
    try check(predictions(Seq(
      Row(LocalDate.of(2024, 2, 29), Instant.parse("2024-03-01T05:30:00Z")),
      Row(LocalDate.of(1969, 12, 31), Instant.parse("1970-01-01T00:00:00Z").minusNanos(500000)),
      Row(null, null))))
    finally spark.conf.set("spark.sql.datetime.java8API.enabled", old)
  }
}
