package io.github.openmle.spark

import io.github.openmle.runtime.OutputRole
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.ml.linalg.{SQLDataTypes, Vector}
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.types.DoubleType
import org.scalatest.BeforeAndAfterAll
import org.scalatest.funsuite.AnyFunSuite

import java.io.{File, FileOutputStream}
import java.nio.file.Files

/**
 * Output columns chosen by role.
 *
 * The transformer used to decide by width alone: one column was a prediction,
 * several were class probabilities with their argmax as the prediction. That
 * misread multi-column predictions. Fixtures, converted by omle-convert, all
 * reading a 2-feature `features` vector:
 *
 *   test_model_roles_3class.omle — logistic regression: y_pred (PREDICTION),
 *                                  y_prob [n, 3] (PROBABILITY)
 *   test_model_multitarget.omle  — CatBoost MultiRMSE: y_pred [n, 2]
 *   test_model_multilabel.omle   — CatBoost MultiLogloss: y_pred [n, 3],
 *                                  y_prob [n, 3]
 *
 * Expected values are each framework's own predictions on ROWS.
 */
class OMLEOutputsSpec extends AnyFunSuite with BeforeAndAfterAll {

  private var spark: SparkSession = _
  private val files = scala.collection.mutable.Map[String, File]()

  private val Rows = Seq((0.1f, 0.2f), (1.5f, -0.5f), (-1.0f, 1.0f))

  override def beforeAll(): Unit = {
    spark = SparkSession.builder().master("local[2]").appName("OMLEOutputsSpec").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    for (n <- Seq("roles_3class", "multitarget", "multilabel"))
      files(n) = extract(s"/test_model_$n.omle")
  }

  override def afterAll(): Unit = {
    files.values.foreach(_.delete())
    if (spark != null) spark.stop()
  }

  private def extract(resource: String): File = {
    val in = getClass.getResourceAsStream(resource)
    assume(in != null, s"$resource not found in test resources")
    val f  = Files.createTempFile("omle_test_", ".omle").toFile
    val os = new FileOutputStream(f)
    try in.transferTo(os) finally { os.close(); in.close() }
    f
  }

  private def model(name: String) = OMLEModel.loadFile(files(name).getAbsolutePath)

  private def transformed(name: String) = {
    val ss = spark; import ss.implicits._
    val df = new VectorAssembler().setInputCols(Array("f0", "f1")).setOutputCol("features")
      .transform(Rows.toDF("f0", "f1").coalesce(1))
    model(name).transform(df).collect()
  }

  private def close(a: Double, b: Double, tol: Double = 1e-4) =
    assert(math.abs(a - b) <= tol, s"expected $b, got $a")

  test("plan: picks outputs by role, then by name, then by width") {
    val byRole = OutputPlan.choose(
      Seq("a" -> OutputRole.PREDICTION, "b" -> OutputRole.PROBABILITY), Map("a" -> 1, "b" -> 3))
    assert(byRole == OutputPlan(Some("a"), 1, Some("b"), 3))
    val byName = OutputPlan.choose(
      Seq("y_prob" -> OutputRole.UNSPECIFIED), Map("y_prob" -> 3))
    assert(byName == OutputPlan(None, 1, Some("y_prob"), 3))
    val legacyWide = OutputPlan.choose(Seq("out" -> OutputRole.UNSPECIFIED), Map("out" -> 4))
    assert(legacyWide == OutputPlan(None, 1, Some("out"), 4))
    val legacyNarrow = OutputPlan.choose(Seq("score" -> OutputRole.UNSPECIFIED), Map("score" -> 1))
    assert(legacyNarrow == OutputPlan(Some("score"), 1, None, 0))
  }

  test("classifier with roles: prediction from y_pred, probability from y_prob") {
    val m = model("roles_3class")
    val schema = m.transformSchema(new org.apache.spark.sql.types.StructType())
    assert(schema("prediction").dataType == DoubleType)
    assert(schema("probability").dataType == SQLDataTypes.VectorType)
    val expProb = Seq(Seq(0.12622, 0.84543, 0.02835), Seq(0.01062, 0.88259, 0.10679),
                      Seq(0.40514, 0.58127, 0.01359))
    transformed("roles_3class").zipWithIndex.foreach { case (row, r) =>
      assert(row.getAs[Double]("prediction") == 1.0)
      val p = row.getAs[Vector]("probability").toArray
      expProb(r).zip(p).foreach { case (e, a) => close(a, e) }
    }
  }

  test("multi-target regression: prediction is a Vector, no probability column") {
    val schema = model("multitarget").transformSchema(new org.apache.spark.sql.types.StructType())
    assert(schema("prediction").dataType == SQLDataTypes.VectorType)
    assert(!schema.fieldNames.contains("probability"))
    val exp = Seq(Seq(0.1554, 0.05146), Seq(0.91707, -0.76234), Seq(-0.65523, 1.17439))
    transformed("multitarget").zipWithIndex.foreach { case (row, r) =>
      val p = row.getAs[Vector]("prediction").toArray
      assert(p.length == 2)
      exp(r).zip(p).foreach { case (e, a) => close(a, e) }
    }
  }

  test("multi-label: prediction is a 0/1 Vector, probability is per label") {
    val schema = model("multilabel").transformSchema(new org.apache.spark.sql.types.StructType())
    assert(schema("prediction").dataType == SQLDataTypes.VectorType)
    assert(schema("probability").dataType == SQLDataTypes.VectorType)
    val expPred = Seq(Seq(1.0, 1.0, 0.0), Seq(1.0, 0.0, 0.0), Seq(0.0, 1.0, 0.0))
    val expProb = Seq(Seq(0.83927, 0.9152, 0.22958), Seq(0.95774, 0.06695, 0.32956),
                      Seq(0.03233, 0.97, 0.08677))
    transformed("multilabel").zipWithIndex.foreach { case (row, r) =>
      assert(row.getAs[Vector]("prediction").toArray.toSeq == expPred(r))
      val p = row.getAs[Vector]("probability").toArray
      expProb(r).zip(p).foreach { case (e, a) => close(a, e) }
    }
  }
}
