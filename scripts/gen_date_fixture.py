"""Generate test_model_dates.omle, OMLEDatesSpec's fixture, by converting a
Spark pipeline with omle-convert.

Run from the repo root (omle-spark/), with pyspark and omle-convert installed:
    python scripts/gen_date_fixture.py

test_model_dates.omle — a SQLTransformer,
    SELECT *, YEAR(d) * 10000 + DATEDIFF(TO_DATE(t), d) * 100 + HOUR(t) AS o
    FROM __THIS__
with d a DATE input and t a TIMESTAMP one, converted with time_zone="UTC";
its one output, o, is the transformer's prediction column.
"""
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
STATEMENT = ("SELECT *, YEAR(d) * 10000 + DATEDIFF(TO_DATE(t), d) * 100 + HOUR(t) AS o "
             "FROM __THIS__")


def main() -> None:
    import omle
    from omle.proto.convert import ir_to_bytes
    from omle_convert.spark import from_spark
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import SQLTransformer
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.master("local[1]").config("spark.ui.enabled", "false")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    frame = spark.createDataFrame([("2024-02-29", "2024-03-01 05:30:00")],
                                  "d string, t string") \
        .selectExpr("CAST(d AS DATE) d", "CAST(t AS TIMESTAMP) t")
    pipe = Pipeline(stages=[SQLTransformer(statement=STATEMENT)]).fit(frame)
    with tempfile.TemporaryDirectory() as tmp:
        pipe.save(f"{tmp}/pipe")
        ir = from_spark(f"{tmp}/pipe", time_zone="UTC", outputs=["o"],
                        column_types={"d": "date", "t": "timestamp"})
    result = omle.validate(ir)
    assert result.is_valid, str(result)
    out = REPO_ROOT / "src" / "test" / "resources" / "test_model_dates.omle"
    data = ir_to_bytes(ir)
    out.write_bytes(data)
    print(f"Wrote {len(data)} bytes to {out}")
    spark.stop()


if __name__ == "__main__":
    main()
