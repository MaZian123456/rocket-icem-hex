"""Pick a common interval count and connect two measured spacings on a structured sheet.
Requires NumPy. Each input line is (arclength, first interval, last interval).
All three numbers must use the same length unit. Run pitch_audit on the final 3-D grid.
"""
from __future__ import annotations
import argparse
import json
import math
from numbers import Integral
import numpy as np

def _check(length, first, last, growth):
    if not np.isfinite([length,first,last,growth]).all() or min(length,first,last)<=0 or growth<1:
        raise ValueError("Positive finite lengths and a finite growth limit >= 1 are required")

def _bounds(n, a, b, rate, fade):
    # Envelope of all non-decreasing sequences in log space with bounded increments.
    if n==1:
        return np.array([a]),np.array([b]),np.zeros(1)
    j=np.arange(n-1,dtype=float)
    z=np.minimum(j+1,n-1-j)
    slopes=math.log(rate)*np.minimum(1.,z/(1.+fade))
    t=np.r_[0.,np.cumsum(slopes)]
    u=np.minimum(b,a+t)
    l=np.maximum(a,b-(t[-1]-t))
    return l,u,t

def _feasible(length,a,b,rate,n,fade=0.):
    if n==1:
        return abs(math.log(length)-a)<1.e-13 and abs(a-b)<1.e-13
    lower,upper,_=_bounds(n,a,b,rate,fade)
    return (float((lower-upper).max())<=2.e-13 and
            np.sum(np.exp(lower))<=length*(1.+3.e-14) and
            np.sum(np.exp(upper))>=length*(1.-3.e-14))

def bridge(length,first,last,n,growth=1.45,fade=2.):
    """Return n+1 arc-length stations. The first and final intervals are prescribed.
    The adjacent ratio is bounded in both directions. Prefer a gradual start and stop.
    """
    _check(length,first,last,growth)
    if not isinstance(n,Integral) or n<1 or not np.isfinite(fade) or fade<0:
        raise ValueError("Use a positive integer interval count and nonnegative fade")
    a,b=sorted(map(math.log,(first,last)))
    if not _feasible(length,a,b,growth,n):
        raise ValueError("Infeasible count or end spacings. Search the shared count or extend the transition")
    if n==1 or first==last:
        return np.linspace(0.,length,n+1)
    # Reduce the end taper only when the nominal taper cannot span the length.
    lo,hi=0.,float(fade)
    if not _feasible(length,a,b,growth,n,hi):
        for _ in range(46):
            mid=.5*(lo+hi)
            if _feasible(length,a,b,growth,n,mid):
                lo=mid
            else:
                hi=mid
        fade=lo
    lower,upper,t=_bounds(n,a,b,growth,fade)
    if t[-1]==0.:
        raise ValueError("A uniform law cannot connect unequal spacings")
    ideal=a+(b-a)*t/t[-1]
    lo,hi=a-b,b-a
    for _ in range(70):
        mid=.5*(lo+hi)
        h=np.exp(np.clip(ideal+mid,lower,upper))
        if h.sum()<length:
            lo=mid
        else:
            hi=mid
    # Close by scaling all stations, never by adding a residual to a tiny end cell.
    z=np.r_[0.,np.cumsum(h)]
    z*=length/z[-1]
    z[-1]=length
    if first>last:
        z=length-z[::-1]
    h=np.diff(z)
    ratio=h[1:]/h[:-1]
    if (h.min()<=0. or abs(h[0]/first-1.)>1.e-9 or abs(h[-1]/last-1.)>1.e-9 or
            max(float(ratio.max()),1./float(ratio.min()))>growth*(1.+2.e-9)):
        raise ArithmeticError("Loss of precision in the station coordinates. Check scale and count")
    return z

def _line_array(lines,growth):
    a=np.asarray(lines,dtype=float)
    if (a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all() or
            (a<=0).any() or not np.isfinite(growth) or growth<1.):
        raise ValueError("Positive finite rows (length,first,last) and a growth limit >= 1 are required")
    return a

def common_counts(lines, growth=1.45, n_min=1,n_max=256):
    """All shared interval counts, testing all measured lines together in linear time."""
    if not (isinstance(n_min,Integral) and isinstance(n_max,Integral) and 1<=n_min<=n_max):
        raise ValueError("Invalid interval search range")
    rows=_line_array(lines,growth)
    length=rows[:,0]
    a=np.log(np.minimum(rows[:,1],rows[:,2]))
    b=np.log(np.maximum(rows[:,1],rows[:,2]))
    lo=np.zeros(len(rows))
    hi=lo.copy()
    slope=math.log(growth)
    ok=[]
    # For n intervals, the smallest feasible sum is the sum of the last n
    # spacings walked backwards from the large end and clipped at the small end.
    # The largest sum has the opposite construction. Both are monotone in n.
    for n in range(1,n_max+1):
        reach=(n-1)*slope
        lo+=np.exp(np.maximum(a,b-reach))
        if (lo>length*(1.+3.e-14)).any() and n>1:
            break
        hi+=np.exp(np.minimum(b,a+reach))
        if n<n_min:
            continue
        if n==1:
            if np.all((np.abs(np.log(length)-a)<1.e-13)&(b-a<1.e-13)):
                ok.append(1)
        elif np.all((b-a<=reach+2.e-13)&(hi>=length*(1.-3.e-14))):
            ok.append(n)
    return ok

def bridge_sheet(lines,n,growth=1.45,fade=2.,chunk=2048):
    """Row-wise arc-length stations for a whole set of compatible swept lines.
    Every input row is (length, first interval, last interval), oriented locally.
    The returned shape is (number_of_lines, n + 1). No transverse smoothing.
    """
    rows=_line_array(lines,growth)
    if (not isinstance(n,Integral) or n<1 or not np.isfinite(fade) or fade<0 or
            not isinstance(chunk,Integral) or chunk<1):
        raise ValueError("Positive integer interval and batch sizes and nonnegative fade required")
    if not common_counts(rows,growth,n,n):
        raise ValueError("The given count is infeasible for one or more measured lines")
    if n==1 or growth==1.:
        out=rows[:,0:1]*np.linspace(0.,1.,n+1)
        return out
    out=np.empty((len(rows),n+1))
    j=np.arange(n-1,dtype=float)
    ramp=np.minimum(j+1,n-1-j)
    for k in range(0,len(rows),chunk):
        raw=rows[k:k+chunk]
        length,first,last=raw.T
        a=np.log(np.minimum(first,last))[:,None]
        b=np.log(np.maximum(first,last))[:,None]
        def bounds(taper):
            slopes=math.log(growth)*np.minimum(1.,ramp/(1.+taper))
            t=np.empty((len(raw),n))
            t[:,0]=0.
            np.cumsum(slopes,axis=1,out=t[:,1:])
            lower=np.maximum(a,b-(t[:, -1:]-t))
            upper=np.minimum(b,a+t)
            feasible=((lower-upper).max(axis=1)<=2.e-13)&(
                np.exp(lower).sum(axis=1)<=length*(1.+3.e-14))&(
                np.exp(upper).sum(axis=1)>=length*(1.-3.e-14))
            return lower,upper,t,feasible[:,None]
        hi=np.full(a.shape,float(fade))
        lower,upper,t,good=bounds(hi)
        if not good.all():
            lo=np.where(good,hi,0.)
            for _ in range(46):
                mid=.5*(lo+hi)
                good=bounds(mid)[3]
                lo=np.where(good,mid,lo)
                hi=np.where(good,hi,mid)
            lower,upper,t,good=bounds(lo)
            if not good.all():
                raise ArithmeticError("Loss of precision in the feasible spacing envelope")
        ideal=a+(b-a)*t/t[:, -1:]
        lo,hi=a-b,b-a
        for _ in range(60):
            mid=.5*(lo+hi)
            h=np.exp(np.clip(ideal+mid,lower,upper))
            too_short=(h.sum(axis=1)<length)[:,None]
            lo=np.where(too_short,mid,lo)
            hi=np.where(too_short,hi,mid)
        block=out[k:k+len(raw)]
        block[:,0]=0.
        np.cumsum(h,axis=1,out=block[:,1:])
        block*=(length/block[:,-1])[:,None]
        block[:,-1]=length
        flip=first>last
        block[flip]=length[flip,None]-block[flip,::-1]
        ds=np.diff(block,axis=1)
        if (not np.isfinite(ds).all() or np.any(ds<=0.) or
                np.max(np.abs(ds[:,0]/first-1.))>1.e-9 or
                np.max(np.abs(ds[:,-1]/last-1.))>1.e-9 or
                np.max(np.abs(np.diff(np.log(ds),axis=1)))>math.log(growth)+2.e-9):
            raise ArithmeticError("Loss of precision in arc-length stations. Check scales and count")
    return out

def sheet_cost(sheet_ids,counts,edits):
    """Exact cell count from one row of three sheet IDs per active mapped block.
    IDs are dense zero-based indices. Exclude blanking/solid blocks before calling.
    """
    ids=np.asarray(sheet_ids)
    n=np.asarray(counts)
    if (ids.ndim!=2 or ids.shape[1]!=3 or ids.dtype.kind not in 'iu' or
            n.ndim!=1 or n.dtype.kind not in 'iu' or not n.size or not ids.size
            or ids.min()<0 or ids.max()>=n.size or np.any(n<=0)):
        raise ValueError("Expected dense, zero-based sheet IDs and positive counts")
    if int(n.max())>2**31-1:
        raise OverflowError("Use a wider count table")
    new=n.astype(np.int64)
    for k,v in edits.items():
        if not isinstance(k,Integral) or not 0<=k<len(new) or not isinstance(v,Integral) or not 1<=v<2**31:
            raise ValueError("Invalid sheet edit")
        new[k]=v
    def total(a):
        if len(ids)*int(a.max())**3>=2**63:
            return sum(math.prod(int(a[j]) for j in t) for t in ids)
        return sum(int(np.prod(a[ids[s:s+250000]],axis=1,dtype=np.int64).sum(dtype=np.int64))
                   for s in range(0,len(ids),250000))
    old_count=total(n)
    new_count=total(new)
    return dict(before=old_count,after=new_count,delta=new_count-old_count,
                reduction_fraction=(old_count-new_count)/old_count)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--line",type=float,nargs=3,action="append",required=True,
                   metavar=("LENGTH","FIRST","LAST"))
    p.add_argument("--growth",type=float,default=1.45)
    p.add_argument("--n-min",type=int,default=1)
    p.add_argument("--n-max",type=int,default=256)
    p.add_argument("--count",type=int)
    p.add_argument("--fade",type=float,default=2.)
    a=p.parse_args()
    ids=common_counts(a.line,a.growth,a.n_min,a.n_max)
    if not ids:
        p.error("No common count. Revisit the transition extent, end pitches, or sheet topology")
    n=a.count if a.count is not None else ids[0]
    if n not in ids:
        p.error(f"Requested count outside feasible set {ids}")
    result=dict(feasible=ids,count=n,lines=[])
    for row in a.line:
        s=bridge(*row,n,a.growth,a.fade)
        ds=np.diff(s)
        r=ds[1:]/ds[:-1]
        result["lines"].append(dict(stations=s.tolist(),spacing=ds.tolist(),
                 max_ratio=float(np.maximum(r,1./r).max()) if len(r) else None))
    print(json.dumps(result,allow_nan=False,indent=2))
if __name__=="__main__":
    main()

