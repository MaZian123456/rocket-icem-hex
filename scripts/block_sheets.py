"""Recover coupled interval counts and orientations from mapped HEX8 block corners.
Use global corner identities, never rounded coordinates, cell counts or GRID labels.
Conforming, active blocks only. Split one-to-many edges into matching blocks first.
"""
from __future__ import annotations
import numpy as np
from msh_audit import njit
from transition_law import sheet_cost

@njit
def _root(parent, signs, a):
    t=a
    orient=1
    while t!=parent[t]:
        orient*=signs[t]
        t=parent[t]
    s=orient
    while a!=t:
        b=parent[a]
        s0=signs[a]
        signs[a]=s
        parent[a]=t
        s*=s0
        a=b
    return t,orient

@njit
def _group(corners,w,order,nslots):
    nb=len(corners)
    par=np.arange(3*nb,dtype=np.int32)
    signs=np.ones(3*nb,dtype=np.int8)
    rank=np.zeros(3*nb,dtype=np.uint8)
    twist=np.zeros(3*nb,dtype=np.uint8)
    # Chain slots by smaller global corner to avoid sorting all 12 edges per block.
    head=np.full(nslots,-1,dtype=np.int32)
    cap=min(12*nb,3*nb+512)
    pairs=np.empty((cap,3),dtype=np.int32)
    nedge=0
    for i in range(nb):
        for a in range(8):
            for b in range(a):
                if corners[i,a]==corners[i,b]:
                    raise ValueError("Collapsed block corner")
        for axis in range(3):
            key=i*3+axis
            step=1<<axis
            for a in range(8):
                if a&step:
                    continue
                p=corners[i,order[a]]
                q=corners[i,order[a+step]]
                lo=min(p,q)
                hi=max(p,q)
                sign=1 if p<q else -1
                k=head[lo]
                while k!=-1 and pairs[k,0]!=hi:
                    k=pairs[k,2]
                if k==-1:
                    if nedge==cap:
                        cap=min(12*nb,cap*2)
                        bigger=np.empty((cap,3),np.int32)
                        bigger[:nedge]=pairs
                        pairs=bigger
                    pairs[nedge,0]=hi
                    pairs[nedge,1]=sign*(key+1)
                    pairs[nedge,2]=head[lo]
                    head[lo]=nedge
                    nedge+=1
                    continue
                old=pairs[k,1]
                other=abs(old)-1
                if w[other]!=w[key]:
                    raise ValueError("Adjacent blocks disagree on the shared edge interval count")
                u,s=_root(par,signs,key)
                v,t=_root(par,signs,other)
                d=s*t*sign*(1 if old>0 else -1)
                if u==v:
                    if d<0:
                        twist[u]=1
                    continue
                if rank[u]<rank[v]:
                    v,u=u,v
                par[v]=u
                signs[v]=d
                twist[u]|=twist[v]
                if rank[u]==rank[v]:
                    rank[u]+=1
    # Stable IDs by first occurrence. The first local direction defines the sign.
    tag=np.full(len(par),-1,np.int32)
    canon=np.empty(len(par),np.int8)
    count=0
    for j in range(len(par)):
        u,s=_root(par,signs,j)
        if tag[u]<0:
            tag[u]=count
            canon[u]=s
            count+=1
    counts=np.empty(count,np.int32)
    reversed_cycle=np.zeros(count,np.uint8)
    ids=np.empty(len(par),np.int32)
    local=np.empty(len(par),np.int8)
    for j in range(len(par)):
        u,s=_root(par,signs,j)
        ids[j]=tag[u]
        local[j]=s*canon[u]
        counts[tag[u]]=w[j]
        reversed_cycle[tag[u]]=twist[u]
    return ids.reshape(nb,3),local.reshape(nb,3),counts,reversed_cycle,nedge

def mapped_sheets(corners,intervals,order="cyclic"):
    """Return (IDs Bx3, orientation Bx3, intervals K, reversed-cycle K, unique edge count).
    cyclic uses standard HEX8 rings 0123 and 4567 with local positive axes 01,03,04.
    tensor uses i as the least significant bit, then j and k. Arrays use interval counts.
    A reversed cycle forces reversal-symmetric spacing, even if counts can change.
    """
    c=np.asarray(corners)
    w=np.asarray(intervals)
    if c.ndim!=2 or not len(c) or c.shape[1]!=8 or c.dtype.kind not in "iu":
        raise ValueError("Expected an integer (blocks,8) array of global corner IDs")
    if w.shape!=(len(c),3) or w.dtype.kind not in "iu" or w.min()<1 or w.max()>2**31-1:
        raise ValueError("Expected positive integer intervals per local direction")
    if order not in ("cyclic","tensor"):
        raise ValueError("Declare cyclic or tensor block corner order")
    if len(c)*12>=2**31:
        raise OverflowError("Use 64-bit sparse edge indices")
    if c.min()<0:
        raise ValueError("Negative corner ID")
    if int(c.max())>=min(2**31-1,max(1048576,len(c)*12)):
        c=np.unique(c,return_inverse=True)[1].reshape(c.shape)
    idx=np.array([0,1,3,2,4,5,7,6] if order=="cyclic" else list(range(8)),np.int32)
    a,b,n,r,m=_group(np.ascontiguousarray(c,dtype=np.int32),
                     np.ascontiguousarray(w,dtype=np.int32).ravel(),idx,int(c.max())+1)
    return a,b,n,r.astype(bool),m

def marginal_cost(ids,counts):
    """Cells affected per added interval with all other counts fixed.
    For blocks repeating a sheet ID, use sheet_cost for the exact finite change.
    """
    ids=np.asarray(ids)
    n=np.asarray(counts)
    sheet_cost(ids,n,{})
    if 3*len(ids)*int(n.max())**2>=2**63:
        raise OverflowError("Use exact Python-integer deltas via sheet_cost")
    cost=np.zeros(len(n),np.int64)
    for j in range(0,len(ids),250000):
        k=ids[j:j+250000]
        v=n[k].astype(np.int64)
        for d in range(3):
            np.add.at(cost,k[:,d],v[:,(d+1)%3]*v[:,(d+2)%3])
    return cost

