package io.github.openmle.spark

import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.types._
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import java.io.{File, FileOutputStream}
import java.nio.file.Files

/**
 * A single matrix input whose features name its columns is read from those
 * DataFrame columns, in the model's order.
 *
 * Fixture: test_model_named_columns.omle, a linear regression
 * y = 2a + 3b + 1 over X [N, 2] with features a, b.
 */
class OMLENamedColumnsSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private var file:  File         = _

  override def beforeAll(): Unit = {
    spark = SparkSession.builder()
      .master("local[2]")
      .appName("OMLENamedColumnsSpec")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    val in = getClass.getResourceAsStream("/test_model_named_columns.omle")
    file = Files.createTempFile("named_columns_", ".omle").toFile
    val out = new FileOutputStream(file)
    try in.transferTo(out) finally { out.close(); in.close() }
  }

  override def afterAll(): Unit = {
    if (file != null) file.delete()
    if (spark != null) spark.stop()
  }

  private def expected(a: Double, b: Double): Double = 2 * a + 3 * b + 1

  private def predictions(df: org.apache.spark.sql.DataFrame, m: OMLEModel): Seq[Double] =
    m.transform(df).select("prediction").collect().map(_.getDouble(0)).toSeq

  test("reads the columns the features name, whatever their order in the DataFrame") {
    val schema = StructType(Seq(
      StructField("id", StringType), StructField("b", DoubleType), StructField("a", DoubleType)))
    val rows = Seq(Row("r0", 1.0, 0.0), Row("r1", 2.0, 4.0), Row("r2", -1.5, 0.5))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(rows), schema)
    val got = predictions(df, OMLEModel.loadFile(file.getPath))
    got.zip(Seq(expected(0, 1), expected(4, 2), expected(0.5, -1.5))).foreach {
      case (g, e) => assert(math.abs(g - e) < 1e-9, s"$g != $e")
    }
  }

  test("integer columns are read as float64") {
    val schema = StructType(Seq(StructField("a", IntegerType), StructField("b", LongType)))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(Seq(Row(3, 2L))), schema)
    assert(math.abs(predictions(df, OMLEModel.loadFile(file.getPath)).head - expected(3, 2)) < 1e-9)
  }

  test("a null is missing (NaN)") {
    val schema = StructType(Seq(StructField("a", DoubleType), StructField("b", DoubleType)))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(Seq(Row(null, 1.0))), schema)
    assert(predictions(df, OMLEModel.loadFile(file.getPath)).head.isNaN)
  }

  test("featuresCol, when set, is read instead of the columns") {
    val schema = StructType(Seq(
      StructField("a", DoubleType), StructField("b", DoubleType),
      StructField("v", org.apache.spark.ml.linalg.SQLDataTypes.VectorType)))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(
      Seq(Row(100.0, 100.0, Vectors.dense(1.0, 2.0)))), schema)
    val m = OMLEModel.loadFile(file.getPath).setFeaturesCol("v")
    assert(math.abs(predictions(df, m).head - expected(1, 2)) < 1e-9)
  }

  test("without all the named columns, the default featuresCol is read") {
    val schema = StructType(Seq(
      StructField("a", DoubleType),
      StructField("features", org.apache.spark.ml.linalg.SQLDataTypes.VectorType)))
    val df = spark.createDataFrame(spark.sparkContext.parallelize(
      Seq(Row(100.0, Vectors.dense(2.0, 1.0)))), schema)
    assert(math.abs(predictions(df, OMLEModel.loadFile(file.getPath)).head - expected(2, 1)) < 1e-9)
  }
}
