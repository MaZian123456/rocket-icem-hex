#!/usr/bin/env python3
"""Read-only HEX8 geometry audit. Requires NumPy. Coordinates are in one caller-chosen length unit."""
from __future__ import annotations
import json
import argparse
from pathlib import Path
import numpy as np

# i-,i+,j-,j+,k-,k+, all pointing INTO the owner. Opposite corners follow the same grid lines.
FACES = np.array([[0,3,7,4], [1,5,6,2], [0,4,5,1], [3,2,6,7], [0,1,2,3], [4,7,6,5]])
OPP = np.array([[1,2,6,5], [0,4,7,3], [3,7,6,2], [0,1,5,4], [4,5,6,7], [0,3,2,1]])
TENSOR = np.array([0,1,3,2,4,5,7,6])

def dot(a, b):
    return np.einsum("...i,...i->...", a, b)

def midpoint(a, axis):
    x, y = np.moveaxis(a, axis, 0)
    return np.stack([x, (x + y)*.5, y], axis=axis)

def coefficients(corners):
    """Return tensor Bernstein coefficients, sample values, minimum corner scaled J and a local scale."""
    n = len(corners)
    p = np.asarray(corners, dtype=np.float64)[:, TENSOR].reshape(n,2,2,2,3)
    # Axes in the dense array are k,j,i. Jacobian columns are i,j,k.
    u = midpoint(midpoint(p[:,:,:,1]-p[:,:,:,0], 1), 2)[:,:,:,None]
    v = midpoint(midpoint(p[:,:,1]-p[:,:,0], 1), 2)[:,:,None,:]
    w = midpoint(midpoint(p[:,1]-p[:,0], 1), 2)[:,None,:,:]
    J = dot(np.cross(u,v),w)
    lengths = [np.sqrt(dot(d,d)) for d in (u,v,w)]
    scale = np.prod([a.max((1,2,3)) for a in lengths], axis=0)
    den = lengths[0]*lengths[1]*lengths[2]
    scaled = np.divide(J,den,out=np.zeros_like(J),where=den>0)[:,::2,::2,::2].min((1,2,3))
    B = J.copy()
    for axis in (1,2,3):
        a,b,c = np.moveaxis(B,axis,0)
        b[:] = 2*b - (a+c)*.5
    return B,J,scaled,scale

def subdivide(B):
    boxes = [B]
    for axis in range(3):
        next_boxes = []
        for box in boxes:
            a,b,c = np.moveaxis(box,axis,0)
            p,q = (a+b)*.5,(b+c)*.5
            m = (p+q)*.5
            next_boxes.extend([np.stack([a,p,m],axis), np.stack([m,q,c],axis)])
        boxes = next_boxes
    return boxes

def lower_bound(B, tol, depth):
    """Subdivision can certify a positive cell even if a coefficient is negative. Avoid false inversion claims."""
    bound = float(B.min())
    if bound > tol:
        return bound, 1
    if B[::2,::2,::2].min() <= 0:
        return bound, -1
    if depth == 0 or B.max() <= tol:
        return bound, 0
    worst = float("inf")
    status = 1
    for child in subdivide(B):
        value, passed = lower_bound(child, tol, depth-1)
        if passed == -1:
            return bound,-1
        worst = min(worst,value)
        status = min(status,passed)
    return worst,status

def _validate_table(t, width, name):
    if t.ndim != 2 or t.shape[1] != width or t.dtype.kind not in "iu" or not len(t):
        raise ValueError(f"{name} must be a nonempty zero-based integer matrix with {width} columns")

def audit(x,h,wall=None,*,height=None,rel=.01,min_d=0.,chunk=16000,depth=3,guard=2e-12):
    """wall rows = [zero-based owner, local face 0..5]. Positive normals and height are tested, not y+."""
    if x.ndim != 2 or x.shape[1] != 3 or len(x)<8 or x.dtype.kind not in "fiu":
        raise ValueError("Expected numeric point array (N,3)")
    _validate_table(h,8,"hex")
    if chunk < 1 or depth < 0 or guard < 0 or min_d<0 or min_d>1 or rel<0 or not np.isfinite([guard,min_d,rel]).all():
        raise ValueError("Invalid chunk, subdivision depth or tolerances")
    if height is not None and (wall is None or not np.isfinite(height) or height<=0):
        raise ValueError("Provide positive height and explicit wall owners")
    for j in range(0,len(x),chunk*8):
        if not np.isfinite(x[j:j+chunk*8]).all():
            raise ValueError(f"Non-finite coordinate near row {j}")
    metrics = ["signed_volume","D27","min_scaled_corner_J","J_lower_bound","sampled_J"]
    minima = {k:float("inf") for k in metrics}
    ids = {}
    flags = dict(repeated_vertex=0,zero_volume=0,negative_volume=0,nonpositive_J=0,
                 unresolved_J=0,D27_below_or_equal_limit=0)
    examples = []
    for a in range(0,len(h),chunk):
        c = h[a:a+chunk]
        if c.min()<0 or c.max()>=len(x):
            raise ValueError(f"Node id out of bounds near cell {a}")
        repeat = (np.diff(np.sort(c, axis=1), axis=1)==0).any(1)
        B,J,scaled,L = coefficients(x[c])
        mn,mx = J.min((1,2,3)),J.max((1,2,3))
        volume = B.mean((1,2,3))
        det = np.divide(mn,mx,out=np.full_like(mn,-1.),where=mx>0)
        lower = B.min((1,2,3))
        tol = guard*L
        status = np.where(mn<=0,-1,1)
        for j in np.flatnonzero((lower<=tol)&(status>0)):
            lower[j],status[j] = lower_bound(B[j],tol[j],depth)
        for name,values in zip(metrics,(volume,det,scaled,lower,mn)):
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid {name} in chunk starting at {a}")
            k = int(values.argmin())
            if values[k] < minima[name]:
                minima[name],ids[name] = float(values[k]),a+k
        marks = (repeat,volume==0,volume<0,status<0,status==0,det<=min_d)
        for key,m in zip(flags,marks):
            flags[key] += int(m.sum())
        if len(examples)<12:
            examples += (a+np.flatnonzero(np.logical_or.reduce(marks))[:12-len(examples)]).tolist()
    result = dict(cells=len(h), nodes=len(x), minimum=minima, zero_based_worst_cell=ids,
                  counts=flags, first_failing_cells=examples, D27_threshold=min_d)
    if wall is not None:
        _validate_table(wall,2,"wall")
        if wall.min()<0 or wall[:,0].max()>=len(h) or wall[:,1].max()>=6:
            raise ValueError("Wall owner or face id is out of range")
        if len(np.unique(wall.astype(np.int64)@np.array([6,1],dtype=np.int64)))!=len(wall):
            raise ValueError("Duplicate wall owner/face")
        lo,hi,sum_h,nfail = float("inf"),float("-inf"),0.,0
        for a in range(0,len(wall),chunk):
            owner,side = wall[a:a+chunk].T
            ids4 = h[owner[:,None],FACES[side]]
            q = np.asarray(x[ids4],dtype=float)
            r = np.asarray(x[h[owner[:,None],OPP[side]]],dtype=float)
            n = np.cross(q[:,2]-q[:,0],q[:,3]-q[:,1])
            length = np.sqrt(dot(n,n))
            if np.any(length<=0):
                raise ValueError("Zero wall area vector")
            w = dot((r-q).mean(1),n)/length
            if not np.isfinite(w).all():
                raise ValueError("Non-finite first-layer height")
            fail = w<=0
            if height is not None:
                fail |= np.abs(w-height)>rel*height
            nfail += int(fail.sum())
            lo,hi = min(lo,float(w.min())),max(hi,float(w.max()))
            sum_h += float(w.sum())
        result["wall_height"] = dict(count=len(wall),target=height,relative_tolerance=rel,
                                     minimum=lo,maximum=hi,mean=sum_h/len(wall),failed=nfail)
        flags["wall_failures"] = nfail
    result["geometry_pass"] = not any(flags.values())
    return result

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("points",type=Path,help="N by 3 .npy, any consistent length unit")
    ap.add_argument("cells",type=Path,help="M by 8 .npy, zero-based conventional HEX8 node order")
    ap.add_argument("--walls",type=Path,help="N by 2 .npy, owner and face (i-, i+, j-, j+, k-, k+)")
    ap.add_argument("--height",type=float,help="Same unit as supplied points")
    ap.add_argument("--rel",type=float,default=.01)
    ap.add_argument("--min-d",type=float,default=0.)
    ap.add_argument("--chunk",type=int,default=16000)
    ap.add_argument("--depth",type=int,default=3)
    a=ap.parse_args()
    def load(path):
        return np.load(path, mmap_mode="r", allow_pickle=False)
    result=audit(load(a.points),load(a.cells),None if not a.walls else load(a.walls),
                 height=a.height,rel=a.rel,min_d=a.min_d,chunk=a.chunk,depth=a.depth)
    print(json.dumps(result,indent=2,allow_nan=False))
    if not result["geometry_pass"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()

