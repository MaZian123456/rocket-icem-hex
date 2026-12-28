"""Strict, read-only ICEM 22.1 native structured mesh round-trip comparison.

This expects this skill's binary layout and unchanged node indexing, after
reopening an ICEM project and writing its pre-mesh on a scratch copy.
Entity rows may be permuted, but their links and node buffers must match.
"""
from pathlib import Path
import argparse
import json
import struct

import numpy as np
from pair_audit import native, need

COLUMNS = {"corner_mesh": (2, 1), "edge_mesh": (4, 2),
           "face_mesh": (7, 4), "block_mesh": (9, 8)}
NODE = np.dtype([("id", ">i4"), ("x", ">f8", (3,))])


def compare(original, recovered):
    paths = Path(original), Path(recovered)
    need(not paths[0].samefile(paths[1]), "Two distinct files are required")
    with paths[0].open("rb") as f:
        n = struct.unpack(">9I", f.read(36))[6]
    need(n > 0, "No pre-mesh nodes")
    fields = [native(p, n, all_fields=True) for p in paths]
    need(fields[0].keys() == fields[1].keys(), "Native field names differ")
    nodes = [np.memmap(p, mode="r", offset=36, shape=(n,), dtype=NODE) for p in paths]
    result = {"identical_nodes": n}
    for a in range(0, n, 262144):
        x, y = (v[a:a + 262144] for v in nodes)
        need(np.all(np.isfinite(x["x"])), f"Non-finite coordinates near row {a}")
        need(np.array_equal(x, y), f"Node ID or position differs near row {a}")
    for key, (width, col) in COLUMNS.items():
        offsets, lengths = zip(*(d[key] for d in fields))
        need(lengths[0] == lengths[1], f"{key} lengths differ {lengths}")
        m = lengths[0] // width
        result[key] = m
        if not m:
            continue
        tables = [np.memmap(p, mode="r", dtype=">i4", offset=offset, shape=(m, width))
                  for p, offset in zip(paths, offsets)]
        order = [np.argsort(t[:, col]) for t in tables]
        ids = tables[0][order[0], col]
        need(np.all(ids[1:] > ids[:-1]), f"Unsupported repeated key in {key}")
        for a in range(0, m, 262144):
            x, y = (t[o[a:a + 262144]] for t, o in zip(tables, order))
            need(np.array_equal(x, y), f"{key} differs near sorted row {a}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("recovered", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.original, args.recovered), indent=2))
