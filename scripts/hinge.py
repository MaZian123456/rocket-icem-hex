#!/usr/bin/env python3
"""Check a fixed, directed hinge from corresponding point pairs. Coordinates and tolerance share units.
Use physically identified correspondences. A moving pivot, translation or independent shape change is an error here.
"""
from __future__ import annotations
import argparse
import json
import numpy as np

def _axis(origin,axis):
    p=np.asarray(origin,float)
    a=np.asarray(axis,float)
    if p.shape!=(3,) or a.shape!=(3,) or not np.isfinite([p,a]).all():
        raise ValueError("Provide a finite origin and directed axis")
    scale=np.linalg.norm(a)
    if not np.isfinite(scale) or scale<=0:
        raise ValueError("Degenerate axis")
    return p,a/scale

def rotate(x,origin,axis,angle_deg):
    p,a=_axis(origin,axis)
    u=np.asarray(x,float)-p
    t=np.radians(angle_deg)
    if u.shape[-1]!=3 or not np.isfinite(u).all() or not np.isfinite(t):
        raise ValueError("Nonfinite or malformed coordinates or angle")
    b=np.einsum("...i,i->...",u,a)[...,None]*a
    return p+b+np.cos(t)*(u-b)+np.sin(t)*np.cross(a,u)

def measure(x,y,origin,axis,tolerance,expected=None,angle_tol=.01):
    """Report a signed angle in (-180,180] and the largest residual over all point pairs."""
    p,a=_axis(origin,axis)
    x=np.asarray(x,float)
    y=np.asarray(y,float)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=3 or len(x)<3:
        raise ValueError("Choose at least three matching landmarks in each pose")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite landmark")
    if not np.isfinite([tolerance,angle_tol]).all() or tolerance<=0 or angle_tol<0:
        raise ValueError("Invalid tolerances")
    u,v=x-p,y-p
    u=u-(u@a)[:,None]*a
    v=v-(v@a)[:,None]*a
    energy=np.sum(u*u)
    if not np.isfinite(energy) or np.sqrt(energy/len(x))<=tolerance:
        raise ValueError("Insufficient radial leverage about the hinge")
    dot=np.sum(u*v)
    cross=np.sum(np.cross(u,v),axis=0)@a
    if np.hypot(dot,cross)<=1.e-12*energy:
        raise ValueError("No resolvable rotation, check correspondences")
    deg=float(np.degrees(np.arctan2(cross,dot)))
    if deg<=-180.:
        deg=180.
    diff=np.linalg.norm(rotate(x,p,a,deg)-y,axis=1)
    i=int(np.argmax(diff))
    if not np.isfinite(diff).all() or diff[i]>tolerance:
        raise ValueError(f"Not a rigid motion about the supplied line, pair {i} differs by {diff[i]:.9g}")
    report={"pairs":len(x),"angle_deg":deg,"max_residual":float(diff[i]),"worst_pair_zero_based":i,
            "rms":float(np.sqrt(np.mean(diff*diff)))}
    if expected is not None:
        err=float((deg-expected+180.)%360.-180.)
        if not np.isfinite(err) or abs(err)>angle_tol:
            raise ValueError(f"Directed angle {deg:.9g} differs from {expected:.9g} degrees")
        report["angle_error_deg"]=err
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pairs",help="Numeric CSV, six columns x0,y0,z0,x1,y1,z1 with no header")
    p.add_argument("--origin",nargs=3,required=True,type=float)
    p.add_argument("--axis",nargs=3,required=True,type=float)
    p.add_argument("--tol",required=True,type=float,help="Maximum pointwise error, in the coordinate units")
    p.add_argument("--expected",type=float,help="Expected change around this directed axis in degrees")
    p.add_argument("--angle-tol",type=float,default=.01,help="Maximum angle error, degrees")
    a=p.parse_args()
    pairs=np.loadtxt(a.pairs,delimiter=",",ndmin=2)
    print(json.dumps(measure(pairs[:,:3],pairs[:,3:],a.origin,a.axis,a.tol,a.expected,a.angle_tol),
                     indent=2,allow_nan=False))

