"""Guard RT-DETRv2's training-only Hungarian matcher dependency."""

import ast
import tomllib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_scipy_is_declared_for_rtdetr():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = project["project"]["optional-dependencies"]["rtdetr"]

    assert any(item.startswith("scipy") for item in deps)


def test_three_class_mapping_does_not_override_num_labels():
    path = ROOT / "src" / "models" / "rtdetrv2.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))

    # The pretrained model loader infers the class count from id2label.
    loader = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "load_pretrained"
    )
    class_loader = next(
        node for node in ast.walk(loader)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "from_pretrained"
        and any(keyword.arg == "ignore_mismatched_sizes" for keyword in node.keywords)
    )
    names = {keyword.arg for keyword in class_loader.keywords}

    assert "id2label" in names
    assert "label2id" in names
    assert "num_labels" not in names
