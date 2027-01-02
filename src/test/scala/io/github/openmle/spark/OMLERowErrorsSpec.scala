package io.github.openmle.spark

import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.types._
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import java.io.{File, FileOutputStream}
import java.nio.file.Files

/**
 * A row error (the omle spec's row errors) fails the Spark job, as the Spark
 * stage the model was converted from would: a StringIndexer with
 * handleInvalid="error", its default, on an unseen label.
 *
 * Fixture: test_model_row_error.omle, written by scripts/gen_row_error_fixture.py:
 * StringIndexer(inputCol="color", outputCol="idx") over "red" (0) and "blue" (1).
 */
class OMLERowErrorsSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private var file:  File         = _

  override def beforeAll(): Unit = {
    spark = SparkSession.builder().master("local[2]").appName("OMLERowErrorsSpec").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    val in = getClass.getResourceAsStream("/test_model_row_error.omle")
    file = Files.createTempFile("row_error_", ".omle").toFile
    val out = new FileOutputStream(file)
    try in.transferTo(out) finally { out.close(); in.close() }
  }

  override def afterAll(): Unit = {
    if (file != null) file.delete()
    if (spark != null) spark.stop()
  }

  private def frame(colors: String*) =
    spark.createDataFrame(spark.sparkContext.parallelize(colors.map(Row(_)), 1),
                          StructType(Seq(StructField("color", StringType))))

  test("known labels score") {
    val got = OMLEModel.loadFile(file.getPath).transform(frame("red", "blue"))
      .select("prediction").collect().map(_.getDouble(0)).toSeq
    assert(got == Seq(0.0, 1.0))
  }

  test("an unseen label fails the job with the row error") {
    val e = intercept[Exception] {
      OMLEModel.loadFile(file.getPath).transform(frame("red", "green")).collect()
    }
    def messages(t: Throwable): List[String] =
      if (t == null) Nil else String.valueOf(t.getMessage) :: messages(t.getCause)
    assert(messages(e).exists(m => m.contains("row 1") && m.contains("'green' is not a known category")),
           messages(e).mkString(" | "))
  }
}
