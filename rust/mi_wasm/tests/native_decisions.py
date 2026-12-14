"""Print native mi_core decisions as JSON with every float as float.hex(x).

Usage: .venv/bin/python rust/mi_wasm/tests/native_decisions.py MODEL.json STREAM.csv
"""
import json
import sys

import mi_core


def hexify(v):
    if isinstance(v, float):
        return float.hex(v)
    if isinstance(v, (list, tuple)):
        return [hexify(x) for x in v]
    return v


def main(model_path, csv_path):
    out = [{k: hexify(v) for k, v in d.items()} for d in mi_core.decode_file(model_path, csv_path)]
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
