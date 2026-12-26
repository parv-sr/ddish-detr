"""Check the published RT-DETRv2 processor contract without downloading weights."""

import ast
from pathlib import Path


def test_rtdetrv2_uses_shared_rtdetr_image_processor():
    path = Path(__file__).resolve().parents[1] / "src" / "models" / "rtdetrv2.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imports = [
        name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "transformers"
        for name in node.names
    ]

    assert imports.count("RTDetrImageProcessor") == 2
    assert imports.count("RTDetrV2ForObjectDetection") == 2
    assert "RTDetrV2ImageProcessor" not in source
