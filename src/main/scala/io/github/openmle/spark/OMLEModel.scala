package io.github.openmle.spark

import io.github.openmle.runtime.{DataType, Model, Output, OutputRole, Tensor}
import org.apache.spark.ml.Transformer
import org.apache.spark.ml.linalg.{SQLDataTypes, Vector, Vectors}
import org.apache.spark.ml.param._
import org.apache.spark.ml.util.Identifiable
import org.apache.spark.sql.types._
import org.apache.spark.sql.{DataFrame, Dataset, Row}
import org.slf4j.LoggerFactory

/**
 * OMLEModel — wraps an OMLE protobuf model as a Spark ML [[Transformer]].
 *
 * Loads a model from a local `.omle` file and applies it to a Spark DataFrame.
 *
 * Input columns are determined by the model's declared input specs:
 *  - Single rank-2 numeric input (shape `[-1, n]`) whose features name its
 *    columns, each a column of the DataFrame: reads those columns, in the
 *    model's order, into the matrix (a converted
 *    `Pipeline([VectorAssembler, ...])` over numeric columns of one type),
 *    unless *featuresCol* is set.
 *  - Any other single rank-2 input, or one when *featuresCol* is set: reads
 *    from *featuresCol* (standard Spark ML convention for pre-assembled
 *    feature vectors).
 *  - Multiple inputs, or a single rank-1 (scalar) input: reads each input by
 *    its spec name directly from the DataFrame.  Individual columns may be
 *    scalar numerics (`DoubleType`, `LongType`, etc.; `DateType` and
 *    `TimestampType` for a DATE or TIMESTAMP input), assembled `Vector`
 *    columns, strings, or -- for a STRING input of shape `[-1, -1]`, one row's
 *    tokens or basket items -- `ArrayType(StringType)`.
 *
 * Numbers go in as float64 (Spark's own width; they used to be rounded to
 * float32 first), and a null number as NaN, OMLE's missing value (it used to
 * be 0). A null string goes in as a null string, OMLE's missing string,
 * distinct from "" (with omle-runtime 0.6.0 or later; earlier ones read it as
 * ""), and a null string prediction comes out as null. A null array is empty.
 *
 * Output columns follow the model's declared outputs, chosen by role
 * (falling back to the names `y_pred` / `y_prob`):
 *  - a prediction output one column wide → *predictionCol* (`DoubleType`)
 *  - a prediction output several columns wide (multi-target regression,
 *    multi-label classification) → *predictionCol* (`VectorType`)
 *  - a string label, declared `[-1]` (as IndexToString gives) → *predictionCol*
 *    (`StringType`)
 *  - a list of strings, declared `[-1, K]` (the items an association-rules
 *    model recommends, padded with ""; a list even when K is 1) →
 *    *predictionCol* (`ArrayType(StringType)`, the padding dropped, as Spark's
 *    FPGrowth gives)
 *  - a probability output → *probabilityCol* (`VectorType`); without a
 *    prediction output, *predictionCol* is its argmax index
 *  - neither (older models): one column → *predictionCol*; several →
 *    *probabilityCol* plus the argmax as *predictionCol*
 *
 * Example — pre-assembled vector (single featuresCol):
 * {{{
 *   val model = OMLEModel.loadFile("/path/to/model.omle")
 *   val predictions = model.transform(assembler.transform(df))
 * }}}
 *
 * Example — scalar columns directly from a raw DataFrame:
 * {{{
 *   // model was converted from Pipeline([VectorAssembler, RF])
 *   // its inputs are "size", "weight", "is_premium" (scalar)
 *   val model = OMLEModel.loadFile("/path/to/pipeline.omle")
 *   val predictions = model.transform(rawDf)
 * }}}
 */
class OMLEModel(override val uid: String) extends Transformer {

  def this() = this(Identifiable.randomUID("omleModel"))

  // ── Params ──────────────────────────────────────────────────────────────────

  val modelPath: Param[String] =
    new Param(this, "modelPath",
      "Local (or HDFS-cached) path to the OMLE serialised model (.omle file)")

  // Needed because a single rank-2 input carries no usable column name: the
  // converter emits the placeholder "X" for it, which is not what the caller's
  // VectorAssembler wrote the vector to. The model cannot know that name, so it
  // has to come from here -- the same reason Spark's own PredictionModel gives
  // every *fitted* model a setFeaturesCol. A rank-2 input whose features name
  // its columns is read from those columns instead, when the DataFrame has
  // them all and this param is not set.
  //
  // Models with multiple or scalar inputs do not use this param at all;
  // inputLayout looks those up by their declared spec names, which are real
  // DataFrame column names by construction.
  val featuresCol: Param[String] =
    new Param(this, "featuresCol",
      "Column containing the assembled feature Vector — used only when the model " +
      "has a single rank-2 input (standard Spark ML convention), and, when it is " +
      "not set, only if the DataFrame lacks a column the input's features name.")

  val predictionCol: Param[String] =
    new Param(this, "predictionCol",
      "Output column name for the model prediction (Double). " +
      "For multi-output models this is the argmax class index.")

  val probabilityCol: Param[String] =
    new Param(this, "probabilityCol",
      "Output column name for class probabilities (Vector). " +
      "Only added when the model has more than one output column per row.")

  setDefault(
    featuresCol    -> "features",
    predictionCol  -> "prediction",
    probabilityCol -> "probability",
  )

  def setModelPath(value: String):      this.type = set(modelPath,     value)
  def setFeaturesCol(value: String):    this.type = set(featuresCol,   value)
  def setPredictionCol(value: String):  this.type = set(predictionCol, value)
  def setProbabilityCol(value: String): this.type = set(probabilityCol, value)

  def getModelPath:      String = $(modelPath)
  def getFeaturesCol:    String = $(featuresCol)
  def getPredictionCol:  String = $(predictionCol)
  def getProbabilityCol: String = $(probabilityCol)

  // ── Load warnings ────────────────────────────────────────────────────────────

  /**
   * The driver reads and logs the runtime's advisories once. Executors do
   * not repeat them. Before 1.0, a different major or minor format version
   * causes a load error.
   */
  @transient private[spark] lazy val loadWarnings: Seq[String] = {
    val m = Model.loadFile($(modelPath), 1)
    val w = try m.warnings().toArray(new Array[String](0)).toSeq finally m.close()
    w.foreach(msg => OMLEModel.log.warn(s"${$(modelPath)}: $msg"))
    w
  }

  /** [[loadWarnings]] as an array, for Java and Python callers. */
  def getLoadWarnings: Array[String] = loadWarnings.toArray

  // ── Output column count ──────────────────────────────────────────────────────

  /**
   * Which model outputs feed which columns, and how wide each is. Determined
   * once on the driver from the output specs and a single dummy prediction.
   */
  private[spark] lazy val outputPlan: OutputPlan = {
    val m = Model.loadFile($(modelPath), 1)
    try {
      // One row of zeros / empty strings, through the same named-tensor path
      // transform() uses, to learn each output's width and dtype.
      val kinds = OMLEModel.inputKinds(m)
      val tensors = Array.tabulate(m.numInputs()) { i =>
        kinds(i) match {
          case InputKind.Numeric => Tensor.ofFlat(Array(0.0), 1, 1)
          case InputKind.Vec | InputKind.Columns =>
            val w = OMLEModel.width(m, i); Tensor.ofFlat(new Array[Double](w), 1, w)
          case InputKind.Str     => Tensor.ofStrings(Array(""), 1, 1)
          case InputKind.StrSeq  => Tensor.ofStringRows(Array(Array.empty[String]))
        }
      }
      // Per-row results: the dummy row may be one the model refuses (an empty
      // string is no category of an encoder that raises row errors), and the
      // outputs' widths and dtypes are all this needs.
      val outs =
        try m.predictNamedRows(Array.tabulate(m.numInputs())(i => m.inputSpec(i).name()), tensors)
          .outputs()
        finally tensors.foreach(_.close())
      // A string output declared [-1, K] is a list (padded items) even when K
      // is 1 -- a rules model with one distinct consequent, or none. Only a
      // rank-1 string output is a single label.
      val lists = m.outputs().filter(_.shape().length >= 2).map(_.name()).toSet
      OutputPlan.choose(m.outputs().toSeq.map(s => (s.name(), s.role())),
                        outs.map(o => o.name() -> o.cols()).toMap,
                        outs.filter(_.isString).map(_.name()).toSet, lists)
    } finally m.close()
  }

  /**
   * Values per row of the main output: the probability vector when there is
   * one, else the prediction. Kept for callers of the former width-only API.
   */
  private[spark] lazy val outputColsPerRow: Int = {
    val p = outputPlan
    if (p.prob.isDefined) p.probWidth else p.predWidth
  }

  // ── Schema ───────────────────────────────────────────────────────────────────

  override def transformSchema(schema: StructType): StructType = {
    val p = outputPlan
    var s = schema
    if (p.prob.isDefined)
      s = s.add(StructField($(probabilityCol), SQLDataTypes.VectorType, nullable = false))
    val predType =
      if (p.predictionIsStringArray) ArrayType(StringType, containsNull = false)
      else if (p.predIsString) StringType
      else if (p.predictionIsVector) SQLDataTypes.VectorType
      else DoubleType
    // A string prediction may be null: a missing string.
    s.add(StructField($(predictionCol), predType, nullable = p.predIsString && !p.predictionIsStringArray))
  }

  // ── Transformer ──────────────────────────────────────────────────────────────

  override def transform(dataset: Dataset[_]): DataFrame = {
    val path         = $(modelPath)
    loadWarnings  // logged on the driver, before any executor loads the model
    val plan         = outputPlan
    val schema       = dataset.schema
    val outputSchema = transformSchema(schema)

    // Compute input layout on the driver (one short model load, closed immediately).
    val layout = inputLayout(path, schema)

    val rdd = dataset.toDF().rdd.mapPartitions { iter =>
      val model = Model.loadFile(path, 1)
      try {
        val rows = iter.toArray
        if (rows.isEmpty) {
          Iterator.empty
        } else {
          // One named tensor per model input, each in its own type.
          val tensors = layout.tensors(rows)
          val output =
            try model.predictNamed(layout.names, tensors)
            finally tensors.foreach(_.close())
          val byName = output.map(o => o.name() -> o).toMap
          val prob   = plan.prob.map(byName)
          val pred   = plan.pred.map(byName)

          // Values in the outputs' own dtypes: getDouble keeps a float64
          // output's width (get() rounds to float32), and string outputs
          // become string columns. Both were read as float32 before, which
          // garbled strings and rounded every probability.
          rows.zipWithIndex.map { case (row, r) =>
            val probVec = prob.map(o =>
              Vectors.dense(Array.tabulate(o.cols())(j => o.getDouble(r, j))))
            val prediction: Any = pred match {
              case Some(o) if o.isString && plan.predictionIsStringArray => o.rowStrings(r).toSeq
              case Some(o) if o.isString => o.getString(r, 0)
              case Some(o) if o.cols() == 1 => o.getDouble(r, 0)
              case Some(o) => Vectors.dense(Array.tabulate(o.cols())(j => o.getDouble(r, j)))
              case None    =>   // no prediction output: the argmax of the probabilities
                val o = prob.get
                (0 until o.cols()).maxBy(j => o.getDouble(r, j)).toDouble
            }
            Row.fromSeq(row.toSeq ++ probVec.toSeq :+ prediction)
          }.iterator
        }
      } finally {
        model.close()
      }
    }

    dataset.sparkSession.createDataFrame(rdd, outputSchema)
  }

  override def copy(extra: ParamMap): OMLEModel = defaultCopy(extra)

  // ── Private helpers ──────────────────────────────────────────────────────────

  /**
   * How each model input is read from a row: a single rank-2 numeric input
   * from the columns its features name (when the DataFrame has them all and
   * `featuresCol` is not set) or else from `featuresCol`, everything else from
   * the column named after the input.
   */
  private def inputLayout(path: String, schema: StructType): InputLayout = {
    val m = Model.loadFile(path, 1)
    try {
      val n     = m.numInputs()
      val kinds = OMLEModel.inputKinds(m)
      val names = Array.tabulate(n)(i => m.inputSpec(i).name())
      val widths = Array.tabulate(n)(i => OMLEModel.width(m, i))
      if (n == 1 && kinds(0) == InputKind.Vec) {
        val features = m.inputSpec(0).featureNames()
        val byColumns = !isSet(featuresCol) && features.length == widths(0) &&
          features.forall(f => f.nonEmpty && schema.fieldNames.contains(f))
        if (byColumns)
          InputLayout(names, Array(features.map(schema.fieldIndex)), widths,
                      Array(InputKind.Columns))
        else
          InputLayout(names, Array(Array(schema.fieldIndex($(featuresCol)))), widths, kinds)
      } else {
        InputLayout(names, names.map(c => Array(schema.fieldIndex(c))), widths, kinds)
      }
    } finally m.close()
  }
}

/** How one model input is fed. */
private[spark] sealed trait InputKind extends Serializable
private[spark] object InputKind {
  /** A scalar number: float64 [n, 1]. */
  case object Numeric extends InputKind
  /** A numeric input several wide, from a `Vector` column: float64 [n, width]. */
  case object Vec extends InputKind
  /** A numeric input several wide, one scalar column per slot: float64 [n, width]. */
  case object Columns extends InputKind
  /** A string: [n, 1]. */
  case object Str extends InputKind
  /** One row's strings (tokens, basket items), from `array<string>`: [n, longest], padded with "". */
  case object StrSeq extends InputKind
}

/**
 * Where each model input comes from, and how it is fed: the row fields it
 * reads (one, or one per slot for [[InputKind.Columns]]).
 */
private[spark] final case class InputLayout(
    names: Array[String], indices: Array[Array[Int]], widths: Array[Int],
    kinds: Array[InputKind]) {

  /** The partition's rows as one named tensor per input; the caller closes them. */
  def tensors(rows: Array[Row]): Array[Tensor] = {
    val n = rows.length
    Array.tabulate(names.length) { i =>
      val idx = indices(i)(0)
      kinds(i) match {
        case InputKind.Numeric =>
          Tensor.ofFlat(Array.tabulate(n)(r => InputLayout.toDouble(rows(r), idx)), n, 1)
        case InputKind.Vec =>
          val w = widths(i)
          val flat = new Array[Double](n * w)
          for (r <- 0 until n) {
            if (rows(r).isNullAt(idx)) java.util.Arrays.fill(flat, r * w, (r + 1) * w, Double.NaN)
            else rows(r).getAs[Vector](idx).foreachActive((c, v) => flat(r * w + c) = v)
          }
          Tensor.ofFlat(flat, n, w)
        case InputKind.Columns =>
          val cols = indices(i)
          val w = cols.length
          val flat = new Array[Double](n * w)
          for (r <- 0 until n; c <- 0 until w) flat(r * w + c) = InputLayout.toDouble(rows(r), cols(c))
          Tensor.ofFlat(flat, n, w)
        case InputKind.Str =>
          // null stays null: a missing string, not "".
          Tensor.ofStrings(Array.tabulate(n)(r =>
            if (rows(r).isNullAt(idx)) null else rows(r).get(idx).toString), n, 1)
        case InputKind.StrSeq =>
          Tensor.ofStringRows(Array.tabulate(n) { r =>
            if (rows(r).isNullAt(idx)) Array.empty[String]
            else rows(r).getSeq[Any](idx).map(v => if (v == null) "" else v.toString).toArray
          })
      }
    }
  }
}

private[spark] object InputLayout {
  /**
   * A numeric column value as Double; null is NaN, OMLE's missing value. A
   * DateType value is the days from 1970-01-01 and a TimestampType one the
   * milliseconds from 1970-01-01T00:00:00Z (rounded down), as the format
   * stores a DATE and a TIMESTAMP input: java.sql.Date and Timestamp, or
   * LocalDate and Instant with spark.sql.datetime.java8API.enabled.
   */
  def toDouble(row: Row, idx: Int): Double =
    if (row.isNullAt(idx)) Double.NaN
    else row.get(idx) match {
      // Spark makes a java.sql.Date of a day at the JVM's local midnight;
      // toLocalDate reads that day back.
      case v: java.sql.Date => v.toLocalDate.toEpochDay.toDouble
      case v: java.time.LocalDate => v.toEpochDay.toDouble
      case v: java.sql.Timestamp => v.getTime.toDouble
      case v: java.time.Instant => v.toEpochMilli.toDouble
      case v: Double  => v
      case v: Float   => v.toDouble
      case v: Int     => v.toDouble
      case v: Long    => v.toDouble
      case v: Short   => v.toDouble
      case v: Byte    => v.toDouble
      case v: Boolean => if (v) 1.0 else 0.0
      case v: java.math.BigDecimal => v.doubleValue()
      case v: Number  => v.doubleValue()
    }
}

/**
 * Which model outputs become `predictionCol` and `probabilityCol`.
 *
 * @param pred      the prediction output, if the model has one
 * @param predWidth its values per row
 * @param prob      the probability output, if the model has one
 * @param probWidth its values per row
 * @param predIsString whether the prediction output holds strings
 * @param predIsList   whether the prediction is declared [-1, K]: a list
 */
private[spark] final case class OutputPlan(
    pred: Option[String], predWidth: Int, prob: Option[String], probWidth: Int,
    predIsString: Boolean = false, predIsList: Boolean = false) {
  /** A numeric prediction several values wide (multi-target, multi-label) is a Vector. */
  def predictionIsVector: Boolean = pred.isDefined && predWidth > 1 && !predIsString
  /** A string prediction several values wide (recommended items) is an array of strings. */
  def predictionIsStringArray: Boolean =
    pred.isDefined && predIsString && (predWidth > 1 || predIsList)
}

private[spark] object OutputPlan {

  /**
   * Pick the outputs by role, then by the conventional names, then — for a
   * model that declares neither — by width as before: one column is a
   * prediction, several are probabilities.
   *
   * It used to go by width alone, which read a multi-target regression's or a
   * multi-label classifier's several prediction columns as class
   * probabilities and replaced the prediction with their argmax.
   */
  def choose(specs: Seq[(String, OutputRole)], widths: Map[String, Int],
             strings: Set[String] = Set.empty, lists: Set[String] = Set.empty): OutputPlan = {
    val present = specs.filter { case (n, _) => widths.contains(n) }
    def find(role: OutputRole, names: Set[String]): Option[String] =
      present.collectFirst { case (n, r) if r == role => n }
        .orElse(present.collectFirst { case (n, _) if names.contains(n) => n })
    var pred = find(OutputRole.PREDICTION, Set("y_pred", "prediction"))
    var prob = find(OutputRole.PROBABILITY, Set("y_prob", "probability"))
    if (pred.isEmpty && prob.isEmpty && present.nonEmpty) {
      val first = present.head._1
      if (widths(first) == 1) pred = Some(first) else prob = Some(first)
    }
    OutputPlan(pred, pred.map(widths).getOrElse(1), prob, prob.map(widths).getOrElse(0),
               predIsString = pred.exists(strings.contains), predIsList = pred.exists(lists.contains))
  }
}

/**
 * Companion object — factory for building an [[OMLEModel]] from a `.omle` file.
 */
object OMLEModel {

  private[spark] val log = LoggerFactory.getLogger(classOf[OMLEModel])

  /**
   * The OMLE format version this runtime reads, "MAJOR.MINOR.PATCH". It comes
   * from the omle-runtime native library, which takes it from the header of
   * omle.proto when it is built; nothing in omle-spark states it.
   */
  def formatVersion: String = Model.formatVersion()

  /** Each input's kind, from its declared dtype and rank. */
  private[spark] def inputKinds(m: Model): Array[InputKind] =
    Array.tabulate(m.numInputs()) { i =>
      val spec = m.inputSpec(i)
      val wide = spec.shape().length >= 2
      (spec.dtype() == DataType.STRING, wide) match {
        case (true, true)   => InputKind.StrSeq
        case (true, false)  => InputKind.Str
        case (false, true)  => InputKind.Vec
        case (false, false) => InputKind.Numeric
      }
    }

  /** Values per row of input i: its declared width, or 1. */
  private[spark] def width(m: Model, i: Int): Int = {
    val s = m.inputSpec(i).shape()
    if (s.length >= 2 && s(1) > 0) s(1).toInt else 1
  }

  /**
   * Build a transformer for the OMLE model at `path`.
   *
   * The file is opened and closed immediately so that a missing path or an
   * unreadable model fails here, on the driver, rather than inside `transform`
   * on every executor, and so that any load warnings ([[OMLEModel#getLoadWarnings]])
   * are logged here once. Only the path is retained: the native model handle is
   * not serialisable, so each partition reloads it from this path at run time.
   *
   * Named `loadFile` to match the Java binding's `Model.loadFile`, and to leave
   * `load` free for `MLReadable`, whose `load(path: String)` means something
   * different -- reading a Spark-ML-serialised stage directory.
   *
   * {{{
   *   val model = OMLEModel.loadFile("/path/to/model.omle")
   *   val predictions = model.transform(df)
   * }}}
   *
   * @throws java.lang.RuntimeException if the model cannot be loaded.
   */
  def loadFile(path: String): OMLEModel = {
    val t = new OMLEModel().setModelPath(path)
    t.loadWarnings  // loads (and closes) the model: fails here, warns here
    t
  }
}
