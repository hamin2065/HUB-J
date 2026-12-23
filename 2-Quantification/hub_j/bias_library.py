"""Load the structured bias criteria used by calibration."""

import json


def load_bias_library(path: str) -> dict:
    with open(path, "r") as f:
        lib = json.load(f)
    if not isinstance(lib, dict) or len(lib) == 0:
        raise ValueError(f"Bias library is empty or invalid: {path}")
    return lib

