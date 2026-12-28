"""Full, direction-independent HEX8 expansion check across every mesh-internal quad.
Use arithmetic opposite-face centres. Each cell reports its largest symmetric ratio to
any neighbour. Run after checking conformity. The MSH entry point uses metres.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from hexcheck import FACES,OPP
from msh_audit import read_header,rebuild,need
try:
    from numba import njit,prange
except ImportError:
    def njit(**opts):
        return lambda f:f
    prange=range

@njit(parallel=True)
def _spans(x,h):
    s=np.empty((len(h),3),np.float64)
    for i in prange(len(h)):
        for d in range(3):
            t=0.
            for k in range(3):
                a=0.
                for j in range(4):
                    a+=x[h[i,OPP[2*d,j]],k]-x[h[i,FACES[2*d,j]],k]
                t+=a*a
            s[i,d]=np.sqrt(t)*.25
    return s

@njit(parallel=True)
def _ratios(n,s):
    out=np.ones(len(n),np.float64)
    side=np.full(len(n),-1,np.int8)
    for i in prange(len(n)):
        for f in range(6):
            k=n[i,f]
            if k<0:
                continue
            if k>=len(n) or k==i:
                side[i]=-2
                break
            j=-1
            for z in range(6):
                if n[k,z]==i:
                    if j!=-1:
                        j=-1
                        break
                    j=z
            if j<0:
                side[i]=-2
                break
            a=s[i,f//2]
            b=s[k,j//2]
            r=max(a,b)/min(a,b)
            if side[i]<0 or r>out[i]:
                out[i]=r
                side[i]=f
    return out,side

def measure(x,h,neighbors,unit="m",return_cells=False):
    """Input uses zero-based HEX8, oriented six-slot neighbours, negative at boundaries.
    Memory after MSH reconstruction is about 42 extra bytes per cell including quantiles.
    """
    need(h.ndim==2 and h.shape[1]==8 and len(h)>0 and h.dtype.kind in 'iu',"Expected HEX8")
    need(neighbors.shape==(len(h),6) and neighbors.dtype.kind=='i',"Signed neighbor table required")
    need(x.ndim==2 and x.shape[1]==3 and x.dtype.kind=='f',"Expected xyz coordinates")
    need(h.min()>=0 and h.max()<len(x),"Corner outside coordinate array")
    s=_spans(x,h)
    need(np.isfinite(s.min()) and s.min()>0. and np.isfinite(s.max()),"Invalid centroid separation")
    values,slot=_ratios(neighbors,s)
    need(slot.min()>=-1 and np.isfinite(values.max()),"Nonreciprocal face or invalid ratio")
    i=int(values.argmax())
    f=int(slot[i])
    pair=None
    if f>=0:
        j=int(neighbors[i,f])
        g=int(np.flatnonzero(neighbors[j]==i)[0])
        ids=h[i,FACES[f]]
        need(np.array_equal(np.sort(ids),np.sort(h[j,FACES[g]])),"Mismatch on peak interface")
        pair=dict(cells=[i,j],sides=[f,g],face_nodes=ids.tolist(),centre=x[ids].mean(axis=0).tolist(),
                  thicknesses=[float(s[i,f//2]),float(s[j,g//2])])
    del s
    levels=[.5,.95,.99,.999,.9999]
    m=np.quantile(values,levels)
    report=dict(cells=len(values),unit=unit,minimum=float(values.min()),maximum=float(values[i]),
                mean=float(values.mean()),quantiles=dict(zip(['p50','p95','p99','p999','p9999'],map(float,m))),
                greater_than={str(t):int(np.count_nonzero(values>t)) for t in (1.5,2,3,5,10,20,50,100)},
                peak=pair)
    if return_cells:
        return report,values,slot
    return report

def from_file(path,scratch,reserve_gib=1.,progress=None):
    info=read_header(path)
    need(np.isfinite(reserve_gib) and reserve_gib>=0.,"Invalid disk reserve")
    with rebuild(info,Path(scratch),(),False,reserve_gib*2**30,progress) as (x,h,nei,_):
        return measure(x,h,nei)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("msh",type=Path)
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--reserve-gib",type=float,default=1.)
    a=p.parse_args()
    print(json.dumps(from_file(a.msh,a.scratch,a.reserve_gib),indent=2,allow_nan=False))

