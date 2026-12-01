#!/usr/bin/env python3
"""Build public/data/projector/digits.json from scikit-learn's handwritten digits.

    scripts/.venv/bin/python scripts/projector-digits.py

Real data: 1797 scans of handwritten digits, each an 8x8 grey-scale image with
pixel values 0 to 16 (the UCI "Optical Recognition of Handwritten Digits" test
set, as shipped in scikit-learn load_digits()). Pixels are stored as unsigned
bytes in row-major order, base64 encoded. The label is the digit.
"""
import base64
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits

OUT = Path(__file__).resolve().parent.parent / "public" / "data" / "projector" / "digits.json"

digits = load_digits()
pixels = digits.data.astype(np.uint8)  # values 0..16, shape (1797, 64)
assert pixels.max() <= 16 and np.array_equal(pixels, digits.data)

doc = {
    "id": "digits",
    "title": "Handwritten digits",
    "description": "1,797 scans of handwritten digits. Each point is an 8 by 8 grey-scale image, so a vector of 64 pixel values from 0 to 16.",
    "source": "E. Alpaydin and C. Kaynak, UCI Optical Recognition of Handwritten Digits, as shipped in scikit-learn load_digits()",
    "license": "UCI data, CC BY 4.0; scikit-learn is BSD-3-Clause",
    "n": int(pixels.shape[0]),
    "dims": int(pixels.shape[1]),
    "image": {"width": 8, "height": 8, "max": 16},
    "labelColumn": "digit",
    "colorColumn": "digit",
    "meta": {"digit": [str(int(t)) for t in digits.target]},
    "encoding": "u8-base64",
    "scale": 1,
    "vectors": base64.b64encode(pixels.tobytes()).decode("ascii"),
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {doc['n']} x {doc['dims']})")
