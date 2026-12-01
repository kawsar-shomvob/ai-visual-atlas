#!/usr/bin/env python3
"""Build public/data/projector/iris.json from scikit-learn's copy of Fisher's Iris data.

    scripts/.venv/bin/python scripts/projector-iris.py

Real data, 150 flowers x 4 measurements in cm (sepal length, sepal width, petal
length, petal width). Nothing is generated or altered.
"""
import json
from pathlib import Path

from sklearn.datasets import load_iris

OUT = Path(__file__).resolve().parent.parent / "public" / "data" / "projector" / "iris.json"

iris = load_iris()
species = [str(iris.target_names[t]) for t in iris.target]

doc = {
    "id": "iris",
    "title": "Iris flowers",
    "description": "150 flowers, 4 measurements each: sepal length, sepal width, petal length and petal width, in cm.",
    "source": "R. A. Fisher (1936), as shipped in scikit-learn load_iris()",
    "license": "UCI Machine Learning Repository, CC BY 4.0; scikit-learn is BSD-3-Clause",
    "n": int(iris.data.shape[0]),
    "dims": int(iris.data.shape[1]),
    "dimNames": [str(n) for n in iris.feature_names],
    "labelColumn": "species",
    "colorColumn": "species",
    "meta": {"species": species},
    "encoding": "json",
    "vectors": [[round(float(v), 1) for v in row] for row in iris.data],
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {doc['n']} x {doc['dims']})")
