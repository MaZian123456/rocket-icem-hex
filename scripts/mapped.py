"""Mapped-block pilot utilities. All dense blocks are [k,j,i,xyz] with i varying fastest.
Only pairs in links can share points. This module never merges a global coordinate cloud by tolerance.
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from collections import deque
import numpy as np
from hexcheck import FACES,TENSOR

AXES = ((1,2),(0,2),(0,1))
LABELS = ("i-", "i+", "j-", "j+", "k-", "k+")
CORNERS = np.array([[c&1,(c>>1)&1,(c>>2)&1] for c in range(8)])
PANELS = np.array([[0,2,4,6], [1,3,5,7], [0,1,4,5], [2,3,6,7], [0,1,2,3], [4,5,6,7]])

def need(test, message):
    if not test:
        raise ValueError(message)

def layers(gap, first, count, ratio_limit=None):
    """Solve gap = first*(1+r+...+r^(count-1)). Return distances starting at the wall."""
    need(np.isfinite([gap,first]).all() and 0 < first <= gap and isinstance(count,int) and count>=1,
         "Invalid thickness, first spacing or interval count")
    if count==1:
        need(first==gap,"A one-cell line must span the exact gap")
        return np.array([0.,gap])
    need(first<gap,"No positive thickness left after the first cell")
    powers = np.arange(count,dtype=float)
    lo,hi = 0.,max(1.,(gap/first)**(1/(count-1)))
    for _ in range(96):
        r = (lo+hi)*.5
        if first*np.sum(r**powers)<gap:
            lo=r
        else:
            hi=r
    r = (lo+hi)*.5
    if ratio_limit is not None:
        need(max(r,1/r)<=ratio_limit*(1+1e-12), f"Adjacent size ratio {max(r,1/r):.5g} exceeds limit")
    steps = np.r_[0.,np.cumsum(first*r**powers)]
    steps[-1] = gap
    need(np.all(np.diff(steps)>0),"Insufficient precision for the final interval")
    return steps

def tfi(boundary, params=None):
    """Three-dimensional transfinite interpolation from six already matched faces of a single chart."""
    p=np.array(boundary,dtype=float,copy=True)
    need(p.ndim==4 and min(p.shape[:3])>=2 and p.shape[3]==3, "Expected [nk+1,nj+1,ni+1,3]")
    if params is None:
        params=[np.linspace(0,1,n) for n in p.shape[:3]]
    need(len(params)==3,"Supply parameters in k,j,i order")
    def project(x,axis):
        t=np.asarray(params[axis],dtype=float)
        need(t.shape==(p.shape[axis],) and t[0]==0 and t[-1]==1 and np.all(np.diff(t)>0),
             "Nonmonotone interpolation coordinates")
        shape=[1,1,1,1]
        shape[axis]=len(t)
        u=t.reshape(shape)
        return np.take(x,[0],axis=axis)*(1-u)+np.take(x,[-1],axis=axis)*u
    for a in range(3):
        need(np.isfinite(np.take(p,[0,-1],axis=a)).all(), "Missing boundary data")
    # Pk + Pj + Pi - PkPj - PkPi - PjPi + PkPjPi.
    z=project(p,0)
    for a in (1,2):
        z += project(p-z,a)
    p[1:-1,1:-1,1:-1] = z[1:-1,1:-1,1:-1]
    return p

def side(block, face):
    need(0<=face<6,"Face indices are i-,i+,j-,j+,k-,k+")
    a=[slice(None)]*3
    a[2-face//2] = -1 if face%2 else 0
    return block[tuple(a)]

def orient(x, perm):
    swap,r,c=perm
    a=x.swapaxes(0,1) if swap else x
    return a[::-1 if r else 1, ::-1 if c else 1]

def matching(a,b,tol):
    hits=[]
    for code in range(8):
        perm=(bool(code&4),bool(code&2),bool(code&1))
        q=orient(b,perm)
        if a.shape==q.shape and np.linalg.norm(a-q,axis=-1).max()<=tol:
            hits.append(perm)
    need(len(hits)==1, "Shared face has no unique matching D4 orientation. Check line counts, geometry and tolerance")
    return hits[0]

def walk(graph,start):
    done={start}
    queue=deque([start])
    while queue:
        a=queue.popleft()
        for b in graph[a]:
            if b not in done:
                queue.append(b)
                done.add(b)
    return done

def sheets(dims,links):
    """Propagate line counts and senses before numbering the independent ICEM directions."""
    m=len(dims)
    graph=[[]for _ in range(3*m)]
    for a,f,b,g,(swap,rev_row,rev_col) in links:
        u,v=AXES[f//2]
        x,y=AXES[g//2]
        if swap:
            x,y=y,x
        for i,j,flip in [(u,x,rev_col),(v,y,rev_row)]:
            need(dims[a,i]==dims[b,j],"Tangential node count mismatch")
            A=3*a+i
            B=3*b+j
            graph[A].append((B,int(flip)))
            graph[B].append((A,int(flip)))
    dm=np.full(m*3,-1,int)
    iv=np.zeros(m*3,int)
    widths=[]
    for s in range(3*m):
        if dm[s]!=-1:
            continue
        dm[s]=len(widths)
        widths.append(int(dims.ravel()[s]))
        work=[s]
        while work:
            a=work.pop()
            for b,flip in graph[a]:
                wanted=iv[a]^flip
                if dm[b]==-1:
                    dm[b],iv[b]=dm[a],wanted
                    work.append(b)
                else:
                    need(dm[b]==dm[a] and iv[b]==wanted,"Twisted index sheet. Re-split the transition")
    dm=dm.reshape(m,3)
    for row in dm:
        need(len(set(row))==3,"Self-intersecting dimension sheet. Split this block or use a different O-grid")
    return np.array(widths),dm,iv.reshape(m,3)

@dataclass
class Atlas:
    xyz: np.ndarray
    grids: list
    zones: list
    links: list
    names: list
    corners: np.ndarray
    anchors: np.ndarray
    widths: np.ndarray
    dm: np.ndarray
    iv: np.ndarray
    hex: np.ndarray
    nei: np.ndarray

    def walls(self, names):
        wanted=set(names)
        need(wanted and wanted<=set(self.names),"Specify all required physical wall names explicitly")
        return np.column_stack(np.nonzero(np.isin(self.nei,[-1-i for i,name in enumerate(self.names) if name in wanted])))

def assemble(patches,zones,links,tol):
    """Each link is (block_a,face_a,block_b,face_b). Each face is either named once or explicitly paired."""
    points=[np.asarray(q,dtype=float) for q in patches]
    n=len(points)
    need(n and len(zones)==n and np.isfinite(tol) and tol>=0,"Invalid patch inputs")
    for p,tags in zip(points,zones):
        need(p.ndim==4 and min(p.shape[:3])>=2 and p.shape[-1]==3 and np.isfinite(p).all(), "Invalid chart")
        need(len(tags)==6, "Each chart requires six face labels")
    dims=np.array([np.array(p.shape[:3][::-1])-1 for p in points],dtype=np.int64)
    offsets=np.r_[0,(dims+1).prod(1).cumsum()]
    count=int(dims.prod(1).sum())
    need(offsets[-1]<2**31 and count<2**31,"Use partitioned indexing for this size")
    parent=np.arange(offsets[-1],dtype=np.int32)
    local=[np.arange(offsets[b],offsets[b+1],dtype=np.int32).reshape(p.shape[:3]) for b,p in enumerate(points)]
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    used=set()
    graph=[set() for _ in range(n)]
    matched=[]
    for a,f,b,g in links:
        need(0<=a<n and 0<=b<n and a!=b and 0<=f<6 and 0<=g<6, "Invalid paired faces")
        need((a,f) not in used and (b,g) not in used, "Nonmanifold face reuse")
        used.update([(a,f),(b,g)])
        graph[a].add(b)
        graph[b].add(a)
        try:
            perm=matching(side(points[a],f), side(points[b],g),tol)
        except ValueError as err:
            raise ValueError(f"Block {a} {LABELS[f]} to block {b} {LABELS[g]}: {err}") from err
        matched.append((a,f,b,g,perm))
        A=side(local[a],f)
        B=orient(side(local[b],g),perm)
        for x,y in zip(A.ravel(),B.ravel()):
            i,j=root(x),root(y)
            parent[max(i,j)]=min(i,j)
    need(len(walk(graph,0))==n,"Pilot expects one connected fluid region")
    names=[]
    for b,tags in enumerate(zones):
        for f,tag in enumerate(tags):
            if (b,f) in used:
                need(tag is None,"An internal join cannot carry a physical boundary name")
            else:
                need(isinstance(tag,str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*",tag),"Unpaired or invalid physical face")
                need(tag.upper() not in {"FLUID","INT_FLUID"},"Reserved family")
                if tag not in names:
                    names.append(tag)
    need(names and len({v.lower() for v in names})==len(names),"Duplicate or empty boundary name list")
    while not np.array_equal(parent,parent[parent]):
        parent=parent[parent]
    unique,inv=np.unique(parent,return_inverse=True)
    inv=inv.ravel().astype(np.int32)
    x=np.vstack([p.reshape(-1,3)for p in points])[unique]
    grids=[inv[p] for p in local]
    for b,(p,q) in enumerate(zip(points,grids)):
        need(np.linalg.norm(x[q]-p,axis=-1).max()<=tol, f"Chained coincidence exceeds tolerance in block {b}")
        need(np.unique(q).size==q.size,f"Collapsed or self-matched chart {b}")
    need(len(np.unique(x,axis=0))==len(x),"Duplicate coordinates remain. Inspect physical seams before merging")
    widths,dm,iv=sheets(dims,matched)
    anchors,corners=np.unique(np.stack([g[::g.shape[0]-1,::g.shape[1]-1,::g.shape[2]-1].ravel()for g in grids]),return_inverse=True)
    corners=corners.reshape(-1,8).astype(np.int32)
    h=np.empty((count,8),np.int32)
    neighbors=np.full((count,6),-2**31,np.int32)
    volume=[]
    off=0
    for b,g in enumerate(grids):
        shape=tuple(np.subtract(g.shape,1))
        sz=int(np.prod(shape))
        idx=np.arange(off,off+sz,dtype=np.int32).reshape(shape)
        volume.append(idx)
        for j,(di,dj,dk) in enumerate(CORNERS[TENSOR]):
            h[off:off+sz,j]=g[dk:dk+shape[0],dj:dj+shape[1],di:di+shape[2]].ravel()
        for a in range(3):
            local_id=np.moveaxis(idx,2-a,0)
            neighbors[local_id[1:],2*a]=local_id[:-1]
            neighbors[local_id[:-1],2*a+1]=local_id[1:]
        for f,tag in enumerate(zones[b]):
            if tag is not None:
                neighbors[side(idx,f),f]=-1-names.index(tag)
        off+=sz
    for a,f,b,g,perm in matched:
        A=side(volume[a],f).ravel()
        B=orient(side(volume[b],g),perm).ravel()
        q=h[A[:,None],FACES[f]]
        r=h[B[:,None],FACES[g][::-1]]
        ok=np.zeros(len(A),bool)
        for shift in range(4):
            ok|=(q==np.roll(r,shift,axis=1)).all(1)
        need(ok.all(),f"Owner/neighbor winding mismatch at {a},{f} to {b},{g}")
        neighbors[A,f]=B
        neighbors[B,g]=A
    need(neighbors.min()>=-len(names),"Unassigned side")
    return Atlas(x,grids,zones,matched,names,corners,anchors,widths,dm,iv,h,neighbors)

