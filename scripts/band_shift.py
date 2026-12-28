"""Sparse trial displacements for a connected row of points on a cylinder or plane.
Requires actual structured station ids, ordered and deduplicated across all joins.
This utility never edits its input. Assess the complete volume star before applying.
"""
from __future__ import annotations
import operator
import numpy as np


def fade(depth, hold):
    """Hold the first 'hold' levels, then smooth the displacement to zero."""
    depth,hold=operator.index(depth),operator.index(hold)
    if not 1<=hold<depth:
        raise ValueError("Keep at least one moving and one fixed level")
    t=np.maximum(0.,np.arange(depth,dtype=float)+1-hold)/(depth-hold)
    return (1.-t)**2*(1.+2*t)


def share(short, long, growth):
    """Fraction of the larger interval to transfer by moving their common point."""
    a,b=np.broadcast_arrays(np.asarray(short,float),np.asarray(long,float))
    if (not np.isfinite(growth) or growth<1 or not np.isfinite(a).all()
        or not np.isfinite(b).all() or np.any(a<=0) or np.any(b<a)):
        raise ValueError("Use finite positive ordered lengths and growth >= 1")
    return np.maximum(0.,(1.-growth*(a/b))/(1.+growth))


def _axis(v):
    a=np.asarray(v,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise ValueError("Use finite triples")
    return a


def _profile(y):
    d=np.linalg.norm(np.diff(y,axis=1),axis=3)
    if not np.isfinite(d).all() or np.any(d<=0):
        raise ValueError("Degenerate station line")
    r=d[:,1:]/d[:,:-1]
    r=np.maximum(r,1./r)
    return r.max(axis=(1,2)).tolist()


def propose(points, station_ids, join, below, above, taper, *, kind="cylinder",
            axis=(1.,0.,0.), origin=(0.,0.,0.), tangential=1., protected=None):
    """Return unique global node ids, proposed coordinates and fallible line diagnostics.

    station_ids[depth, station, column] follows physical lines through shared nodes.
    Depth 0 is on the outer boundary. 'join' is fixed. Row join +/- k moves
    toward the join by a share of its side's first interval. The next, untouched
    station must be supplied on each side. 'below' and 'above' start at k=1.
    The cylinder preserves each radius. A plane preserves each axial coordinate.
    Pass the global boolean protected mask to reject a protected id in moving rows.
    """
    x=np.asarray(points)
    b=np.asarray(station_ids)
    if (x.ndim!=2 or x.shape[1]!=3 or x.dtype.kind!="f" or b.ndim!=3 or
            b.dtype.kind not in "ui" or b.size==0 or b.min()<0 or b.max()>=len(x)):
        raise ValueError("Check points and integer [depth, station, column] indices")
    if np.unique(b).size!=b.size:
        raise ValueError("Identify seam duplicates once and unfold the ribbon before moving")
    j=operator.index(join)
    level=np.asarray(taper,float)
    if (level.shape!=(len(b),) or len(level)<2 or not np.isfinite(level).all()
            or level[0]!=1 or level[-1]!=0 or np.any(np.diff(level)>0)):
        raise ValueError("A nonincreasing weight is required for each level from 1 to 0")
    if not np.isfinite(tangential) or tangential<0:
        raise ValueError("Invalid circumferential multiplier")
    if kind not in ("cylinder","plane"):
        raise ValueError("Choose cylinder or plane")
    if protected is not None:
        protected=np.asarray(protected)
        if protected.shape!=(len(x),) or protected.dtype!=bool:
            raise ValueError("Use a global boolean protected-node mask")
    u=_axis(axis)
    o=_axis(origin)
    n=np.linalg.norm(u)
    if n==0 or not np.isfinite(n):
        raise ValueError("Invalid axis")
    u=u/n
    y=x[b].astype(float,copy=False)
    new=y.copy()
    move=np.zeros(b.shape,bool)
    if j<=0 or j>=b.shape[1]-1:
        raise ValueError("Select an internal join")
    if kind=="cylinder":
        p=y[0]-o
        d=np.linalg.norm(p-(p@u)[...,None]*u,axis=-1)
    else:
        d=(y[0]-o)@u
    # A wrong axis or mixed boundary is a setup error. All interior radii may differ.
    if not np.allclose(d,d.flat[0],rtol=1.e-9,atol=1.e-8):
        raise ValueError("Surface violates its cylinder or plane constraint")
    for direction,shares in ((-1,below),(1,above)):
        a=np.asarray(shares,float)
        if (a.ndim!=1 or not np.isfinite(a).all() or np.any(a<0) or np.any(a>=1)
                or np.any(np.diff(a)>0) or not 0<=j+direction*(len(a)+1)<b.shape[1]):
            raise ValueError("Supply decreasing fractions in [0,1) and fixed end rows")
        edge=y[:,j]-y[:,j+direction]
        for k,weight in enumerate(a,1):
            if weight==0:
                continue
            row=j+direction*k
            active=level>0
            ids=b[active,row]
            if protected is not None and protected[ids].any():
                raise ValueError("Trial would move a protected point")
            v=edge[active]*level[active,None,None]*weight
            p=y[active,row]-o
            if kind=="plane":
                candidate=p+v-(v@u)[...,None]*u
            else:
                axial=(p@u)[...,None]
                r=p-axial*u
                rho=np.linalg.norm(r,axis=-1,keepdims=True)
                if np.any(rho<=0):
                    raise ValueError("Axis point inside the annular ribbon")
                t=np.cross(u,r)
                angle=(v*t).sum(-1,keepdims=True)*tangential/(rho*rho)
                candidate=(axial+(v@u)[...,None])*u+np.cos(angle)*r+np.sin(angle)*t
            new[active,row]=candidate+o
            move[active,row]=True
    if not np.isfinite(new).all() or np.any((np.diff(y,axis=1)*np.diff(new,axis=1)).sum(-1)<=0):
        raise ValueError("Invalid displacement or reversed station edge")
    review=dict(station_peak_before=_profile(y),station_peak_after=_profile(new),
                moving=int(move.sum()),needs_volume_checks=True)
    return b[move],new[move],review

