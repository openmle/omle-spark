package io.github.openmle.spark

import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.types.{ArrayType, DoubleType, StringType}
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import java.io.{File, FileOutputStream}

/**
 * String and float64 outputs. The transformer read every output as float32:
 * a string prediction came out as garbage numbers and float64 values were
 * rounded. Fixtures from scripts/gen_string_fixtures.py:
 *
 *   test_model_label.omle — idx -> {0: cat, 1: dog, 2: bird}, null otherwise
 *   test_model_rules.omle — item -> recommended items, by the rules
 *                           {milk} -> bread, {milk} -> butter, {bread} -> jam
 *   test_model_basket.omle — the same rules reading an array<string> basket
 *   test_model_f64.omle   — x -> x - 1e-9
 */
class OMLEStringOutputsSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private val files = scala.collection.mutable.Map[String, File]()

  override def beforeAll(): Unit = {
    spark = SparkSession.builder().master("local[2]").appName("OMLEStringOutputsSpec").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    for (n <- Seq("label", "rules", "basket", "one_rule", "f64")) files(n) = extract(s"/test_model_$n.omle")
  }

  override def afterAll(): Unit = {
    files.values.foreach(_.delete())
    if (spark != null) spark.stop()
  }

  private def extract(resource: String): File = {
    val in = getClass.getResourceAsStream(resource)
    require(in != null, s"$resource not found")
    val f = File.createTempFile("omle", ".omle")
    val out = new FileOutputStream(f)
    try in.transferTo(out) finally { out.close(); in.close() }
    f
  }

  test("a string label is a StringType prediction") {
    val ss = spark; import ss.implicits._
    val df = Seq(2.0, 0.0, 7.0, 1.0).toDF("idx")
    val model = OMLEModel.loadFile(files("label").getPath)
    val out = model.transform(df)
    assert(out.schema("prediction").dataType == StringType)
    assert(out.select("prediction").as[String].collect().toSeq == Seq("bird", "cat", null, "dog"))
  }

  test("recommended items are an array of strings, padding dropped") {
    val ss = spark; import ss.implicits._
    val df = Seq("milk", "bread", "tea").toDF("item")
    val model = OMLEModel.loadFile(files("rules").getPath)
    val out = model.transform(df)
    assert(out.schema("prediction").dataType == ArrayType(StringType, containsNull = false))
    assert(out.select("prediction").as[Seq[String]].collect().toSeq ==
      Seq(Seq("bread", "butter"), Seq("jam"), Seq.empty[String]))
  }

  test("a float64 prediction keeps its width") {
    val ss = spark; import ss.implicits._
    import org.apache.spark.ml.linalg.Vectors
    val df = Seq(Tuple1(Vectors.dense(1.0))).toDF("features")
    val model = OMLEModel.loadFile(files("f64").getPath)
    val out = model.transform(df)
    assert(out.schema("prediction").dataType == DoubleType)
    assert(out.select("prediction").as[Double].head() == 1.0 - 1e-9)
  }

  test("OutputPlan: a wide string prediction is an array, not a vector") {
    val plan = OutputPlan.choose(Seq("prediction" -> io.github.openmle.runtime.OutputRole.PREDICTION),
                                 Map("prediction" -> 3), Set("prediction"))
    assert(plan.predIsString && plan.predictionIsStringArray && !plan.predictionIsVector)
  }

  test("an array<string> basket goes in whole, ragged and null rows included") {
    val ss = spark; import ss.implicits._
    val df = Seq(Seq("milk"), Seq("milk", "bread"), Seq("bread"), null, Seq.empty[String],
                 Seq("t\u00e9", "milk")).toDF("items")
    val out = OMLEModel.loadFile(files("basket").getPath).transform(df)
    assert(out.schema("prediction").dataType == ArrayType(StringType, containsNull = false))
    assert(out.select("prediction").as[Seq[String]].collect().toSeq ==
      Seq(Seq("bread", "butter"), Seq("butter", "jam"), Seq("jam"), Seq(), Seq(),
          Seq("bread", "butter")))
  }

  test("numbers go in as float64, a null number as NaN") {
    val ss = spark; import ss.implicits._
    import org.apache.spark.ml.linalg.Vectors
    // 1 + 1e-12 would be 1 after float32; the model subtracts 1e-9.
    val df = Seq(Tuple1(Vectors.dense(1.0 + 1e-12))).toDF("features")
    val got = OMLEModel.loadFile(files("f64").getPath).transform(df)
      .select("prediction").as[Double].head()
    assert(math.abs(got - ((1.0 + 1e-12) - 1e-9)) < 1e-16)
    val idx = Seq(Option(2.0), Option.empty[Double]).toDF("idx")
    val labels = OMLEModel.loadFile(files("label").getPath).transform(idx)
      .select("prediction").as[String].collect().toSeq
    assert(labels == Seq("bird", null))   // NaN has no label: null
  }

  test("a list one column wide is still an array (declared [-1, 1])") {
    val ss = spark; import ss.implicits._
    val df = Seq(Seq("milk"), Seq("tea")).toDF("items")
    val out = OMLEModel.loadFile(files("one_rule").getPath).transform(df)
    assert(out.schema("prediction").dataType == ArrayType(StringType, containsNull = false))
    assert(out.select("prediction").as[Seq[String]].collect().toSeq == Seq(Seq("bread"), Seq()))
  }
}
