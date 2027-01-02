"""Generate test_model_row_error.omle, OMLERowErrorsSpec's fixture, by
converting a Spark StringIndexer with omle-convert.

Run from the repo root (omle-spark/), with pyspark and omle-convert installed:
    python scripts/gen_row_error_fixture.py

test_model_row_error.omle — StringIndexer(inputCol="color", outputCol="idx")
fitted on ["red", "blue", "red"] with handleInvalid="error", Spark's default:
"red" is 0, "blue" 1, and an unseen label or a null is a row error, as Spark
raises.
"""
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    from pyspark.ml.feature import StringIndexer
    from pyspark.sql import SparkSession

    import omle
    from omle.proto.convert import ir_to_bytes
    from omle_convert.spark import from_spark

    spark = SparkSession.builder.master("local[1]").config("spark.ui.enabled", "false").getOrCreate()
    train = spark.createDataFrame([("red",), ("blue",), ("red",)], "color string")
    stage = StringIndexer(inputCol="color", outputCol="idx").fit(train)
    with tempfile.TemporaryDirectory() as tmp:
        stage.save(f"{tmp}/si")
        ir = from_spark(f"{tmp}/si")
    result = omle.validate(ir)
    assert result.is_valid, str(result)
    out = REPO_ROOT / "src" / "test" / "resources" / "test_model_row_error.omle"
    data = ir_to_bytes(ir)
    out.write_bytes(data)
    print(f"Wrote {len(data)} bytes to {out}")
    spark.stop()


if __name__ == "__main__":
    main()
