"""Generate the string- and float64-output fixtures for omle-spark and the
omle-runtime Java tests.

Run from the repo root (omle-spark/):
    python scripts/gen_string_fixtures.py

Writes to src/test/resources/ here and, when the sibling checkout exists, to
../omle-runtime/java/src/test/resources/:

test_model_label.omle — Spark's IndexToString as a model: input "idx" (FLOAT64,
    [-1]) through MapValues {0: "cat", 1: "dog", 2: "bird"} to "label"
    (STRING, [-1], PREDICTION). An index with no label maps to "".

test_model_rules.omle — association rules: input "item" (STRING, [-1], one item
    per row) to "prediction" (STRING, [-1, 2], PREDICTION), the consequents of
    the rules {milk} -> bread, {milk} -> butter, {bread} -> jam, padded with "".

test_model_basket.omle — the same rules reading "items" (STRING, [-1, -1]):
    one basket per row, a Spark array<string> column.

test_model_one_rule.omle — one rule, {milk} -> bread: output declared [-1, 1],
    one column wide but still a list.

test_model_f64.omle — StandardScaler with mean 1e-9: input "x" (FLOAT64,
    [-1, 1]) to "y" (FLOAT64, [-1, 1], PREDICTION). 1.0 -> 0.999999999, which
    float32 rounds back to 1.0.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_OMLE_SRC = REPO_ROOT.parent / "omle" / "src"
if _OMLE_SRC.exists():
    sys.path.insert(0, str(_OMLE_SRC))

import omle  # noqa: E402
from omle.ir.enums import DataType, OutputRole  # noqa: E402
from omle.ir.interface import InputSpec, OutputSpec  # noqa: E402
from omle.ir.model import OMLEModel  # noqa: E402
from omle.ir.node import Node, NodeInput, NodeOutput  # noqa: E402
from omle.ir.tensor import Tensor  # noqa: E402
from omle.ir.types import NameRef, TensorType  # noqa: E402
from omle.proto.convert import ir_to_bytes  # noqa: E402

PRED = OutputRole.PREDICTION


def label_model() -> bytes:
    node = Node(domain="omle.feature", op="MapValues", inputs=[NodeInput(name=NameRef("idx"))],
                outputs=[NodeOutput(name="label", role=PRED)], attributes=[
                    omle.Attribute(name="keys", tensor=Tensor(
                        type=TensorType(dtype=DataType.FLOAT64, shape=[3]),
                        float64_data=[0.0, 1.0, 2.0])),
                    omle.Attribute(name="values", tensor=Tensor(
                        type=TensorType(dtype=DataType.STRING, shape=[3]),
                        string_data=["cat", "dog", "bird"]))])
    return ir_to_bytes(OMLEModel(
        inputs=[InputSpec(name="idx", type=TensorType(dtype=DataType.FLOAT64, shape=[-1]))],
        outputs=[OutputSpec(name="label", role=PRED,
                            type=TensorType(dtype=DataType.STRING, shape=[-1]))],
        nodes=[node]))


def rules_model() -> bytes:
    node = Node(domain="omle.ml", op="AssociationRules", inputs=[NodeInput(name=NameRef("item"))],
                outputs=[NodeOutput(name="prediction", role=PRED)], attributes=[
                    omle.Attribute(name="antecedents", strings=["milk", "milk", "bread"]),
                    omle.Attribute(name="antecedent_offsets", ints=[0, 1, 2, 3]),
                    omle.Attribute(name="consequents", strings=["bread", "butter", "jam"]),
                    omle.Attribute(name="consequent_offsets", ints=[0, 1, 2, 3])])
    return ir_to_bytes(OMLEModel(
        inputs=[InputSpec(name="item", type=TensorType(dtype=DataType.STRING, shape=[-1]))],
        outputs=[OutputSpec(name="prediction", role=PRED,
                            type=TensorType(dtype=DataType.STRING, shape=[-1, 3]))],
        nodes=[node]))


def basket_model() -> bytes:
    """The same rules, reading a basket per row: "items" (STRING, [-1, -1])."""
    node = Node(domain="omle.ml", op="AssociationRules", inputs=[NodeInput(name=NameRef("items"))],
                outputs=[NodeOutput(name="prediction", role=PRED)], attributes=[
                    omle.Attribute(name="antecedents", strings=["milk", "milk", "bread"]),
                    omle.Attribute(name="antecedent_offsets", ints=[0, 1, 2, 3]),
                    omle.Attribute(name="consequents", strings=["bread", "butter", "jam"]),
                    omle.Attribute(name="consequent_offsets", ints=[0, 1, 2, 3])])
    return ir_to_bytes(OMLEModel(
        inputs=[InputSpec(name="items", type=TensorType(dtype=DataType.STRING, shape=[-1, -1]))],
        outputs=[OutputSpec(name="prediction", role=PRED,
                            type=TensorType(dtype=DataType.STRING, shape=[-1, 3]))],
        nodes=[node]))


def one_rule_model() -> bytes:
    """One rule, {milk} -> bread, reading "items" (STRING, [-1, -1]): the output
    is one column wide, declared [-1, 1], and is still a list."""
    node = Node(domain="omle.ml", op="AssociationRules", inputs=[NodeInput(name=NameRef("items"))],
                outputs=[NodeOutput(name="prediction", role=PRED)], attributes=[
                    omle.Attribute(name="antecedents", strings=["milk"]),
                    omle.Attribute(name="antecedent_offsets", ints=[0, 1]),
                    omle.Attribute(name="consequents", strings=["bread"]),
                    omle.Attribute(name="consequent_offsets", ints=[0, 1])])
    return ir_to_bytes(OMLEModel(
        inputs=[InputSpec(name="items", type=TensorType(dtype=DataType.STRING, shape=[-1, -1]))],
        outputs=[OutputSpec(name="prediction", role=PRED,
                            type=TensorType(dtype=DataType.STRING, shape=[-1, 1]))],
        nodes=[node]))


def f64_model() -> bytes:
    node = Node(domain="omle.feature", op="StandardScaler", inputs=[NodeInput(name=NameRef("x"))],
                outputs=[NodeOutput(name="y", role=PRED)], attributes=[
                    omle.Attribute(name="mean", tensor=Tensor(
                        type=TensorType(dtype=DataType.FLOAT64, shape=[1]), float64_data=[1e-9])),
                    omle.Attribute(name="scale", tensor=Tensor(
                        type=TensorType(dtype=DataType.FLOAT64, shape=[1]), float64_data=[1.0]))])
    return ir_to_bytes(OMLEModel(
        inputs=[InputSpec(name="x", type=TensorType(dtype=DataType.FLOAT64, shape=[-1, 1]))],
        outputs=[OutputSpec(name="y", role=PRED,
                            type=TensorType(dtype=DataType.FLOAT64, shape=[-1, 1]))],
        nodes=[node]))


if __name__ == "__main__":
    targets = [REPO_ROOT / "src" / "test" / "resources"]
    java = REPO_ROOT.parent / "omle-runtime" / "java" / "src" / "test" / "resources"
    if java.exists():
        targets.append(java)
    for name, make in [("test_model_label.omle", label_model),
                       ("test_model_rules.omle", rules_model),
                       ("test_model_basket.omle", basket_model),
                       ("test_model_one_rule.omle", one_rule_model),
                       ("test_model_f64.omle", f64_model)]:
        data = make()
        for d in targets:
            (d / name).write_bytes(data)
            print(f"Wrote {len(data)} bytes to {d / name}")
