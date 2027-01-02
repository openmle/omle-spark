# OMLE Spark

[![PyPI](https://img.shields.io/pypi/v/omle-spark.svg)](https://pypi.org/project/omle-spark/)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.openmle/omle-spark_2.13.svg?label=maven%20%28scala%202.13%29)](https://central.sonatype.com/artifact/io.github.openmle/omle-spark_2.13)
[![Maven Central](https://img.shields.io/maven-central/v/io.github.openmle/omle-spark_2.12.svg?label=maven%20%28scala%202.12%29)](https://central.sonatype.com/artifact/io.github.openmle/omle-spark_2.12)
[![Tests](https://github.com/openmle/omle-spark/actions/workflows/test.yml/badge.svg)](https://github.com/openmle/omle-spark/actions/workflows/test.yml)

Score [OMLE](https://github.com/openmle/omle) models on Spark DataFrames, from
Scala or PySpark.

`OMLEModel` is a plain Spark ML `Transformer`, so it drops into a `Pipeline`
like any other stage. Scoring runs natively inside the executors — one
[omle-runtime](https://github.com/openmle/omle-runtime) session per partition —
rather than through a Python UDF.

---

## Installation

### Scala

```scala
libraryDependencies += "io.github.openmle" %% "omle-spark" % "0.7.0"
```

Cross-built for Scala 2.12 and 2.13, which is not cosmetic: Spark 3.5 is built
against 2.12 and Spark 4.x against 2.13, and the two are binary incompatible.
`%%` picks the right one from your `scalaVersion`. In Maven the Scala version is
part of the artifact id:

```xml
<dependency>
  <groupId>io.github.openmle</groupId>
  <artifactId>omle-spark_2.13</artifactId>
  <version>0.7.0</version>
</dependency>
```

The `omle-runtime` jar comes transitively and carries the native library for
every supported platform at JNA's resource paths, so each executor JVM extracts
its own copy and nothing has to be installed on the nodes.

### PySpark

```bash
pip install omle-spark
```

The wheel bundles every jar the JVM side needs — the transformer for both Scala
versions, `omle-runtime`, and JNA — and picks the pair matching the installed
PySpark. Jars cannot be added to a JVM that is already running, so they have to
be named when the session is built:

```python
import omle_spark
from pyspark.sql import SparkSession

spark = (SparkSession.builder
         .config("spark.jars", omle_spark.jars_classpath())
         .getOrCreate())
```

`spark.jars` ships them to the executors too. Configuring this after
`getOrCreate()` has no effect, and `transform` then fails with `'JavaPackage'
object is not callable` — which names no cause.

---

## Scala

```scala
import io.github.openmle.spark.OMLEModel
import org.apache.spark.ml.feature.VectorAssembler

val df = Seq((0.1f, 0.9f), (0.7f, 0.2f)).toDF("f0", "f1")

val features = new VectorAssembler()
  .setInputCols(Array("f0", "f1"))
  .setOutputCol("features")
  .transform(df)

// loadFile opens the model once on the driver, so a bad path fails here
// rather than inside transform on every executor.
val model = OMLEModel.loadFile("/path/to/model.omle")
  .setFeaturesCol("features")
  .setPredictionCol("prediction")
  .setProbabilityCol("probability")

model.transform(features).select("prediction", "probability").show()
```

Output columns follow the model's declared outputs, chosen by their role
(prediction, probability), or failing that by the names `y_pred` and `y_prob`:

| The model has | `prediction` | `probability` |
|---|---|---|
| a one-column prediction (regression, classification) | `Double` | `Vector`, if it also has probabilities |
| a multi-column prediction (multi-target regression, multi-label classification) | `Vector`, one value per target or label | `Vector`, if it also has probabilities |
| probabilities only | `Double`, their argmax index | `Vector` |
| a string label, declared `[-1]` (as `IndexToString` gives) | `String` | |
| a list of strings, declared `[-1, K]` (the items an association-rules model such as FPGrowth recommends; a list even when K is 1) | `Array[String]`, the `""` padding dropped, as Spark's FPGrowth gives | |

Values are read in the output's own dtype: float64 outputs keep their full
width (they used to be rounded to float32), and string outputs become string
columns (they used to come out as garbage numbers). Needs omle-runtime 0.5.5.

A model that declares neither role nor name falls back to the width of its
first output: one column is `prediction`, several are `probability` plus their
argmax. Selecting `probability` on a model without probabilities fails.

`OMLEModel.formatVersion` reports the OMLE format version the runtime reads
from `omle.proto`. The runtime reads models of its own minor version and older
ones back to 0.8, the oldest whose field numbers the format keeps (0.8 stores
expressions as text). A newer minor version loads with a warning unless its
verification cases pass, and a minor version older than 0.8 or another major
version is rejected, because its field numbers may differ. For example, a 0.8.x runtime accepts 0.8.2,
warns on 0.9.0, and rejects 0.7.0.

The driver logs load warnings once when the model is loaded or first used.
`getLoadWarnings` returns those messages.

## PySpark

Input columns are resolved from the model's declared input specs. A model with a
single rank-2 numeric input (`[-1, n_features]`) whose features name its
columns reads those columns straight from the DataFrame, in the model's order
whatever their order in the DataFrame, so no `VectorAssembler` is needed. That
is how omle-convert writes a pipeline over numeric columns of one type, such as
`Pipeline([VectorAssembler(["a", "b"]), StandardScaler(), LogisticRegression()])`
on double columns `a` and `b`. Numbers of any type go in as float64, and a null
as NaN. It needs omle-runtime 0.7.0, which reports an input's feature names
(`InputSpec.featureNames`):

```python
# The model's one input is X [-1, 2], its features named "a" and "b".
model = OMLEModel.loadFile("/path/to/pipeline.omle")
predictions = model.transform(raw_df)      # raw_df has columns "a" and "b"
```

Setting `featuresCol` reads the assembled vector from that column instead. So
does a rank-2 input whose features do not name every column, or a DataFrame
that lacks one of the named columns. `featuresCol` is the usual Spark ML
convention for a pre-assembled vector:

```python
from omle_spark import OMLEModel
from pyspark.ml.feature import VectorAssembler

assembler = VectorAssembler(inputCols=["f0", "f1"], outputCol="features")

model = OMLEModel.loadFile("/path/to/model.omle")
predictions = model.transform(assembler.transform(df))
predictions.select("prediction", "probability").show()
```

A model with multiple or scalar inputs reads each one by its spec name straight
from the DataFrame, so no `VectorAssembler` is needed. Each input's column may
be a number, a `Vector`, a string, or, for a string input of shape `[-1, -1]`
(one row's tokens or basket items, as an association-rules model reads), an
`array<string>`. A DATE or TIMESTAMP input reads a `date` or `timestamp`
column, as the days from 1970-01-01 and the milliseconds from the epoch
(rounded down) the format stores; this needs omle-runtime 0.8.0. Numbers go in
as float64; a null number (or date) is NaN, OMLE's missing value, and a null
string or array is empty:

```python
# Converted from Pipeline([VectorAssembler(["age", "income"]), RandomForestClassifier()])
# with age an int column and income a double: columns of different types are
# inputs of their own, the scalar columns "age" and "income".
model = OMLEModel.loadFile("/path/to/pipeline.omle")
predictions = model.transform(raw_df)      # raw_df has columns "age" and "income"
```

The API mirrors the Scala side: the `OMLEModel.loadFile` factory, and the
setters `setModelPath`, `setFeaturesCol`, `setPredictionCol` and
`setProbabilityCol`, each returning `self` for chaining. `OMLEModel(modelPath=...)`
still works and defers loading, which is what you want when the file only
becomes readable on the executors.

---

## Building from source

```bash
sbt +package        # both Scala versions -> target/scala-2.1x/
sbt +test           # ScalaTest against a local SparkSession
```

`omle-runtime` is resolved from Maven Central; the pinned version is
`omleRuntimeVersion` at the top of `build.sbt`. Nothing here compiles C++, and
no sibling checkout is needed.

For the Python wheel, the jars have to be staged into the package first:

```bash
sbt +package
sbt 'set Compile / fullClasspath / exportJars := true' \
    'export Compile / dependencyClasspath' \
  | tr ':' '\n' | grep '\.jar$' > target/dependency-jars.txt
python scripts/stage_jars.py
cd python && pip install -e ".[dev]" && pytest
```

`stage_jars.py` reads that dependency list rather than searching the Coursier
cache, whose layout differs by platform.

### Test fixtures

`src/test/resources/*.omle` are generated by `scripts/gen_test_fixtures.py`,
which builds them through the `omle` Python IR from a sibling checkout. Run it
only when the models themselves need to change.

`test_model_2f.omle` also exists in omle-runtime's Java tests. The two were
produced by a single script while the projects shared a repository; they are
independent now, so a change here has to be mirrored there deliberately.

`test_model_label.omle`, `test_model_rules.omle` and `test_model_f64.omle`
(string and float64 outputs) come from `scripts/gen_string_fixtures.py`, which
writes them here and into omle-runtime's Java test resources.

To test against an unreleased omle-runtime, `mvn install -Drevision=<v>-SNAPSHOT`
in `omle-runtime/java`, then `sbt -Domle.runtime.version=<v>-SNAPSHOT test`
(with `JAVA_TOOL_OPTIONS=-Djna.library.path=<dir of libomleruntime>` when the
local jar carries no native library).

---

## Related projects

- [`omle`](https://github.com/openmle/omle) — the model IR and format
- [`omle-convert`](https://github.com/openmle/omle-convert) — converters from
  scikit-learn, XGBoost, LightGBM, CatBoost and Spark ML
- [`omle-runtime`](https://github.com/openmle/omle-runtime) — the C++ inference
  engine this builds on
- [`omle-server`](https://github.com/openmle/omle-server) — OIP inference server

## Contributing

See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Install the git hooks with
`pre-commit install`; CI runs the same configuration over all files.

## License

Apache-2.0
