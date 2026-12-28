#!/usr/bin/env python3
"""Measure actual QUAD4 far-field transitions on a complete, consistently oriented closed boundary.
Inputs use zero-based vertex indices. Pass caps and side together so seams are included.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

def measure(points, quads, batch=80000):
    if points.ndim != 2 or points.shape[1] != 3 or not np.issubdtype(points.dtype, np.number):
        raise ValueError("Expected (N,3) point coordinates")
    if quads.ndim != 2 or quads.shape[1] != 4 or not len(quads) or quads.dtype.kind not in "iu":
        raise ValueError("Expected (M,4) integer quad corners in boundary-loop order")
    if quads.min() < 0 or quads.max() >= len(points) or len(points) > 2**31-1 or batch < 1:
        raise ValueError("Check node numbering, block size, or integer width")
    a = np.asarray(quads, dtype=np.int64)
    b = a[:, [1, 2, 3, 0]]
    ab = (a*len(points) + b).ravel()
    ba = (b*len(points) + a).ravel()
    i, j = ab.argsort(), ba.argsort()
    if np.any(ab[i] != ba[j]) or np.any(np.diff(ab[i]) == 0) or np.any(a == b):
        raise ValueError("Check unpaired, reversed, or multiply used boundary edges")
    opp = np.empty(len(i), dtype=np.int64)
    opp[i] = j
    opp = opp.reshape((-1, 4))
    del ab, ba, i, j, a, b
    length = np.empty(quads.shape, dtype=np.float64)
    area = np.empty(len(quads), dtype=np.float64)
    sine = np.empty_like(area)
    for start in range(0, len(quads), batch):
        part = slice(start, start+batch)
        pos = np.asarray(points[quads[part]], dtype=np.float64)
        if not np.isfinite(pos).all():
            raise ValueError("Nonfinite coordinate")
        r = np.roll(pos, -1, axis=1)-pos
        g = np.cross(np.roll(r, 1, axis=1), r)
        normal = g.mean(axis=1)
        size = np.linalg.norm(normal, axis=1)
        le = np.linalg.norm(r, axis=2)
        if np.any(size <= 0) or np.any(le <= 0):
            raise ValueError("Degenerate quad")
        length[part] = le
        area[part] = size
        projections = (g*normal[:, None, :]).sum(axis=2)/size[:, None]
        sine[part] = (projections/(le*np.roll(le, 1, axis=1))).min(axis=1)
    if np.any(sine <= 0):
        raise ValueError(f"Folded or concave projected quad at row {int(sine.argmin())}")
    def ratio(u, v):
        return np.maximum(u/v, v/u)
    width = .5*(np.roll(length, -1, axis=1)+np.roll(length, 1, axis=1))
    ra = ratio(area[:, None], area[opp//4])
    rw = ratio(width, width.ravel()[opp])
    return dict(aspect=length.max(1)/length.min(1), projected_area=area, corner_sine=sine,
                area_jump=ra.max(1), width_jump=rw.max(1)), opp

def report(points, quads, groups=None):
    metrics, adj = measure(points, quads)
    return summarize(points, quads, metrics, adj, groups)

def summarize(points, quads, metrics, adj, groups=None):
    """Split one already measured closed surface into reports without severing seams."""
    sections = {"all": np.ones(len(quads), bool)}
    if groups is not None:
        if groups.ndim != 1 or len(groups) != len(quads):
            raise ValueError("One group id per boundary quad is required")
        for label in np.unique(groups):
            sections[f"group_{label}"] = groups == label
        rim = np.any(groups[adj//4] != groups[:, None], axis=1)
        if rim.any():
            sections["seam_faces"] = rim
    out = {}
    for group, mask in sections.items():
        ids = np.flatnonzero(mask)
        data = dict(count=len(ids))
        for name, values in metrics.items():
            v = values[ids]
            worst = int(ids[v.argmin() if name=="corner_sine" else v.argmax()])
            stats = np.percentile(v, [0, 1, 50, 95, 99, 99.9, 100])
            d = dict(zip(("min","p01","p50","p95","p99","p999","max"), stats.tolist()))
            d.update(row_0based=worst, centre=points[quads[worst]].mean(0).tolist())
            data[name] = d
        out[group] = data
    return out

def test():
    p = np.array([[i,j,k] for k in range(2) for j in range(2) for i in range(2)], float)
    q = np.array([[0,4,6,2],[1,3,7,5],[0,1,5,4],[2,6,7,3],[0,2,3,1],[4,5,7,6]])
    assert report(p, q)["all"]["aspect"]["max"] == 1.
    r = report(p*[2.,1.,1.], q, np.array([0,0,1,1,1,1]))
    for name in ["aspect","width_jump","area_jump"]:
        assert r["all"][name]["max"] == 2.
    assert r["seam_faces"]["count"]==6
    for bad in (q[:-1], q[[0,0,1,2,3,4,5]], np.vstack((q[0,::-1],q[1:]))):
        try:
            measure(p,bad)
        except ValueError:
            continue
        raise AssertionError("Bad boundary accepted")
    print("Closed boundary, seam, and invalid edge tests passed")

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points", nargs="?", type=Path)
    ap.add_argument("quads", nargs="?", type=Path)
    ap.add_argument("--groups",type=Path)
    ap.add_argument("--test",action="store_true")
    args=ap.parse_args()
    if args.test:
        test()
    elif args.points and args.quads:
        def load(p):
            return np.load(p, mmap_mode="r", allow_pickle=False)
        print(json.dumps(report(load(args.points),load(args.quads),
                                load(args.groups) if args.groups else None), indent=2))
    else:
        ap.error("Provide points.npy quads.npy, or use --test")

