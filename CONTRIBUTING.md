# Contributing to omle-spark

Thanks for your interest. This document covers how to work on this repository —
setup, the layout, and the checks a change needs to pass.

By participating you agree to abide by the [Code of Conduct](CODE_OF_CONDUCT.md).

## What lives here

`OMLEModel`, a Spark ML `Transformer` that scores OMLE models on DataFrames, from
Scala or PySpark:

- the **Scala transformer** at the repository root, published to Maven Central
  as `io.github.openmle:omle-spark_2.12` and `_2.13`, and
- the **PySpark wrapper** in `python/`, published to PyPI as `omle-spark`, which
  ships the transformer's jars.

Scoring itself is done by
[omle-runtime](https://github.com/openmle/omle-runtime), through its Java
bindings, one session per partition — a change to *how a model executes*
belongs there. This repository owns the Spark surface: binding DataFrame columns
to the model's inputs, and its outputs to columns.

The other repositories of the ecosystem. Please open a change against the one
that owns the code:

| Repository | Owns |
|---|---|
| [omle](https://github.com/openmle/omle) | Format, registries, validation, Python SDK |
| [omle-convert](https://github.com/openmle/omle-convert) | Converters from trained models to `.omle` |
| [omle-runtime](https://github.com/openmle/omle-runtime) | C++ inference runtime this transformer scores with, Python/Java bindings |
| [omle-server](https://github.com/openmle/omle-server) | REST and gRPC inference server built on omle-runtime |
| [omle-viewer](https://github.com/openmle/omle-viewer) | Interactive DAG viewer, and [omle.js](https://github.com/openmle/omle-viewer/tree/main/omle.js), the TypeScript loader and execution engine it is built on |
| [omle-models](https://github.com/openmle/omle-models) | Example models in the OMLE format, the notebooks that export them, and links to open each in the viewer |

## Getting started

Requires JDK 17 and [sbt](https://www.scala-sbt.org/).

```bash
sbt +test      # the Scala suite, under Scala 2.12 and 2.13
sbt +package   # both jars
```

The omle-runtime release to build against is `omleRuntimeVersion` in
`build.sbt`, resolved from Maven Central with its native libraries, so there is
nothing to build first. To test against a local omle-runtime, `mvn install` in
its `java/` directory and pass the snapshot's version:

```bash
sbt -Domle.runtime.version=0.8.0-SNAPSHOT +test
```

### The PySpark wrapper

The Python tests load the jars staged into `python/omle_spark/jars/`, the same
directory the wheel ships, so build and stage them first:

```bash
sbt +package
python scripts/stage_jars.py

cd python
pip install pyspark -e ".[dev]"
pytest -q
```

## Layout

```
build.sbt                     Scala versions, Spark and omle-runtime versions, POM metadata
src/main/scala/.../spark/     OMLEModel, the transformer
src/test/scala/.../spark/     the Scala suite
src/test/resources/           fixture models the suites load
scripts/
  stage_jars.py               copies the built jars into python/omle_spark/jars/
  gen_test_fixtures.py        write the fixture models, with omle (a sibling
  gen_string_fixtures.py      checkout, else the installed package)
python/
  omle_spark/                 the PySpark wrapper
  tests/                      its suite, mirroring the Scala one
```

A Spark cluster only loads a jar built for its own Scala version, so the Spark
version follows from the Scala version (see the note in `build.sbt`): Scala 2.12
builds against Spark 3.5, and 2.13 against Spark 4. Both are built and tested.

## Code style

Follow the style of the surrounding Scala. Python is checked by
[ruff](https://docs.astral.sh/ruff/) (`ruff.toml`).

## Pre-commit hooks (optional)

```bash
pip install pre-commit
pre-commit install
```

Runs whitespace and merge-conflict checks, and ruff on the Python code.

## Tests and CI

`.github/workflows/test.yml` runs on pushes to `main` and the `rel-*` branches
and on pull requests into them:

- `lint`: the pre-commit hooks on every file,
- `scala`: `sbt +test` on Linux and macOS, and
- `pyspark`: the Python suite against PySpark 3.5 and 4.x, each with the jar for
  its Scala version.

Please add a test with any behaviour change, in the Scala suite and, when the
PySpark wrapper is affected, its mirror in `python/tests/`.

## Releasing

Releases are driven by git tags: the version comes from the tag, via sbt-dynver
for the jars and setuptools-scm for the wheel. Push a tag and
`.github/workflows/publish.yml` publishes the signed jars for both Scala
versions to Maven Central and the wheel, with both jars, to PyPI:

```bash
git tag v0.7.0
git push origin v0.7.0
```

The wheel needs the omle-runtime release in `build.sbt` to be on Maven Central
with its native libraries.

## Reporting bugs

Include the model file (or the script that produced it), the Spark and Scala
versions, the DataFrame schema, and the observed versus expected output. The
same model scored by omle-runtime directly is the most useful comparison: a
difference there points at this repository.

## License

Contributions are accepted under the [Apache License 2.0](LICENSE), in
accordance with section 5 of that license. There is no separate CLA.
