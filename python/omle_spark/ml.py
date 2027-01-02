"""PySpark wrapper for OMLEModel.

Mirrors the Spark ML Python API pattern: a thin Python class that delegates
``transform`` to the JVM-side ``io.github.openmle.spark.OMLEModel`` Scala class.

The JARs this needs ship inside the package, so nothing has to be built and no
native library has to be installed. They must be on the class-path before the
JVM starts, which means naming them when the session is built::

    import omle_spark
    spark = (SparkSession.builder
             .config("spark.jars", omle_spark.jars_classpath())
             .getOrCreate())

``spark.jars`` also ships them to the executors, and JNA extracts the right
``libomleruntime`` for each node's platform out of the omle-runtime JAR, so
``-Djna.library.path`` is not needed. Setting this after ``getOrCreate()`` has
no effect and ``transform`` then fails with ``'JavaPackage' object is not
callable``.

Input columns are resolved from the model's declared input specs:

* **Single rank-2 numeric input whose features name its columns**: reads
  those columns directly from the DataFrame, in the model's order, unless
  *featuresCol* is set — no ``VectorAssembler`` required. This is how
  omle-convert writes a pipeline over numeric columns of one type.
  Needs omle-runtime 0.7.0.
* **Any other single rank-2 input** (shape ``[-1, n_features]``), or one when
  *featuresCol* is set or the DataFrame lacks a named column: reads from
  *featuresCol* (standard Spark ML convention for pre-assembled feature vectors).
* **Multiple inputs or scalar inputs**: reads each input by its spec name
  directly from the DataFrame — no ``VectorAssembler`` required.
  A DATE or TIMESTAMP input reads a ``date`` or ``timestamp`` column.
  Needs omle-runtime 0.8.0.

Examples
--------
Pre-assembled vector (single featuresCol)::

    from pyspark.ml.feature import VectorAssembler
    assembler = VectorAssembler(inputCols=["f0", "f1"], outputCol="features")
    model = OMLEModel.loadFile("/path/to/model.omle")
    predictions = model.transform(assembler.transform(df))

Columns from a raw DataFrame (pipeline model)::

    # model was converted from Pipeline([VectorAssembler([\"a\",\"b\"]), RF])
    # on double columns: its one input is X [-1, 2], features \"a\" and \"b\"
    # (columns of different types would be the scalar inputs \"a\" and \"b\")
    model = OMLEModel.loadFile("/path/to/pipeline.omle")
    predictions = model.transform(raw_df)   # raw_df has columns \"a\", \"b\"
"""

from __future__ import annotations

import warnings

from pyspark import keyword_only
from pyspark.ml.param import Param, Params, TypeConverters
from pyspark.ml.wrapper import JavaTransformer


class OMLEModel(JavaTransformer):
    """Spark ML Transformer that scores an OMLE model.

    Loads an OMLE protobuf model from *modelPath* and applies it to a
    DataFrame.  The input features are read from the columns the model's
    inputs name (see the module docstring), or from a single assembled
    :class:`pyspark.ml.linalg.Vector` column (*featuresCol*), which
    :class:`~pyspark.ml.feature.VectorAssembler` builds from individual
    numeric columns.

    Output columns follow the model's declared outputs, chosen by role
    (falling back to the names ``y_pred`` / ``y_prob``):

    * a one-column prediction → *predictionCol* (``DoubleType``)
    * a multi-column prediction (multi-target, multi-label) → *predictionCol*
      (``VectorType``)
    * a probability output → *probabilityCol* (``VectorType``); with no
      prediction output, *predictionCol* is its argmax index

    Parameters
    ----------
    modelPath : str
        Local (or HDFS-cached) path to the ``.omle`` model file.
    featuresCol : str, default ``"features"``
        Column containing the assembled feature ``Vector``. Read for a model
        with a single rank-2 input when it is set, or when that input's
        features do not name columns the DataFrame has.
    predictionCol : str, default ``"prediction"``
        Name of the output prediction column.
    probabilityCol : str, default ``"probability"``
        Name of the output probability column (multi-output models only).
    """

    modelPath = Param(
        Params._dummy(),
        "modelPath",
        "Local (or HDFS-cached) path to the OMLE serialised model (.omle file)",
        typeConverter=TypeConverters.toString,
    )
    featuresCol = Param(
        Params._dummy(),
        "featuresCol",
        "Column containing the assembled feature Vector",
        typeConverter=TypeConverters.toString,
    )
    predictionCol = Param(
        Params._dummy(),
        "predictionCol",
        "Output column name for the model prediction (Double)",
        typeConverter=TypeConverters.toString,
    )
    probabilityCol = Param(
        Params._dummy(),
        "probabilityCol",
        "Output column name for class probabilities (Vector); added only for multi-output models",
        typeConverter=TypeConverters.toString,
    )

    @keyword_only
    def __init__(
        self,
        *,
        modelPath: str | None = None,
        featuresCol: str = "features",
        predictionCol: str = "prediction",
        probabilityCol: str = "probability",
    ) -> None:
        super().__init__()
        self._java_obj = self._new_java_obj(
            "io.github.openmle.spark.OMLEModel", self.uid
        )
        self._setDefault(
            featuresCol="features",
            predictionCol="prediction",
            probabilityCol="probability",
        )
        kwargs = self._input_kwargs
        self.setParams(**kwargs)

    @keyword_only
    def setParams(
        self,
        *,
        modelPath: str | None = None,
        featuresCol: str = "features",
        predictionCol: str = "prediction",
        probabilityCol: str = "probability",
    ) -> OMLEModel:
        """Set parameters; returns ``self``."""
        kwargs = self._input_kwargs
        return self._set(**kwargs)

    # ── Factory ──────────────────────────────────────────────────────────────

    @classmethod
    def loadFile(cls, path: str) -> OMLEModel:
        """Build a transformer for the ``.omle`` model at *path*.

        The file is opened and closed on the driver first, so a missing path or
        an unreadable model raises here rather than inside ``transform`` on
        every executor. Only the path is kept: the native model handle is not
        serialisable, so each partition reloads it at run time.

        Validation is delegated to the Scala companion's ``loadFile``, so both
        bindings accept and reject exactly the same files.

        Named ``loadFile`` rather than ``load_file`` to match the rest of this
        class and the Spark ML Python API, which are camelCase throughout, and
        ``load`` is left free for ``MLReadable``.

        Parameters
        ----------
        path : str
            Local (or HDFS-cached) path to the ``.omle`` model file.

        Returns
        -------
        OMLEModel
            A transformer with *modelPath* set to *path*.

        Raises
        ------
        RuntimeError
            If no active :class:`~pyspark.SparkContext` is available, since the
            JVM is needed to read the model.
        Py4JJavaError
            If the model cannot be loaded.

        Examples
        --------
        ::

            model = OMLEModel.loadFile("/path/to/model.omle")
            predictions = model.transform(df)
        """
        from pyspark import SparkContext

        sc = SparkContext._active_spark_context
        if sc is None:
            raise RuntimeError(
                "OMLEModel.loadFile needs an active SparkContext to read the "
                "model on the driver; create a SparkSession first, or use "
                "OMLEModel(modelPath=...) to defer loading."
            )
        # Discarded: this call exists for its exceptions and load warnings.
        # Constructing through the Param below is what makes copy() and JVM
        # sync work.
        loaded = sc._jvm.io.github.openmle.spark.OMLEModel.loadFile(path)
        for msg in loaded.getLoadWarnings():
            warnings.warn(f"omle-spark: {path}: {msg}", RuntimeWarning, stacklevel=2)
        return cls(modelPath=path)

    # ── Format version and load warnings ────────────────────────────────────

    @staticmethod
    def formatVersion() -> str:
        """The OMLE format version this runtime reads, ``"MAJOR.MINOR.PATCH"``.

        It comes from the omle-runtime native library, which takes it from the
        header of ``omle.proto`` when it is built. Needs an active SparkContext.
        """
        from pyspark import SparkContext

        sc = SparkContext._active_spark_context
        if sc is None:
            raise RuntimeError("OMLEModel.formatVersion needs an active SparkContext")
        return str(sc._jvm.io.github.openmle.spark.OMLEModel.formatVersion())

    def getLoadWarnings(self) -> list[str]:
        """The runtime's advisories on loading the model, usually none.

        :meth:`loadFile` emits each advisory as a ``RuntimeWarning``. Before
        1.0, a different major or minor format version causes a load error.
        """
        self._transfer_params_to_java()
        return [str(w) for w in self._java_obj.getLoadWarnings()]

    # ── Setters ──────────────────────────────────────────────────────────────

    def setModelPath(self, value: str) -> OMLEModel:
        return self._set(modelPath=value)

    def setFeaturesCol(self, value: str) -> OMLEModel:
        return self._set(featuresCol=value)

    def setPredictionCol(self, value: str) -> OMLEModel:
        return self._set(predictionCol=value)

    def setProbabilityCol(self, value: str) -> OMLEModel:
        return self._set(probabilityCol=value)

    # ── Getters ──────────────────────────────────────────────────────────────

    def getModelPath(self) -> str:
        return self.getOrDefault(self.modelPath)

    def getFeaturesCol(self) -> str:
        return self.getOrDefault(self.featuresCol)

    def getPredictionCol(self) -> str:
        return self.getOrDefault(self.predictionCol)

    def getProbabilityCol(self) -> str:
        return self.getOrDefault(self.probabilityCol)
