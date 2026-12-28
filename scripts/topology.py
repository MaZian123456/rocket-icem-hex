"""Full integer connectivity audit for a conformal HEX8 fluid region. NumPy, optional Numba.
No geometric tolerances and no merging. Use hexcheck.py separately for geometry.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np
from hexcheck import FACES

try:
    from numba import njit
except ImportError:
    def njit(f):
        return f

def local_table():
    table=np.empty((8,3,4),np.int32)
    for i in range(8):
        f,j=np.where(FACES==i)
        table[i]=np.column_stack((f,FACES[f,(j-1)%4],FACES[f,(j+2)%4],FACES[f,(j+1)%4]))
    return table

@njit
def root(p,x):
    while p[x]!=x:
        p[x]=p[p[x]]
        x=p[x]
    return x

@njit
def join(p,x,y):
    a=root(p,x)
    b=root(p,y)
    if a==b:
        return 0
    p[b]=a
    return 1

@njit
def incident(h,n,off,refs):
    off[:]=0
    for a in range(len(h)):
        for j in range(8):
            x=h[a,j]
            if not 0<=x<n:
                raise ValueError("Node outside the point table")
            for k in range(j):
                if h[a,k]==x:
                    raise ValueError("Repeated vertex in a cell")
            off[x]+=1
    s=0
    peak=0
    for i in range(n):
        if off[i]==0:
            raise ValueError("Unused point id")
        peak=max(peak,off[i])
        s+=off[i]
        off[i]=s
    off[n]=s
    for a in range(len(h)):
        for j in range(8):
            x=h[a,j]
            off[x]-=1
            refs[off[x]]=8*a+j
    return peak

@njit
def pair(h,neighbors,off,refs,local):
    tree=np.arange(len(h),dtype=np.int32)
    components=len(h)
    exterior=0
    for i in range(len(h)):
        for f in range(6):
            v=h[i,FACES[f,0]]
            a=h[i,FACES[f,1]]
            b=h[i,FACES[f,2]]
            c=h[i,FACES[f,3]]
            owner=-1
            slot=-1
            for j in range(off[v],off[v+1]):
                candidate=refs[j]//8
                if candidate==i:
                    continue
                k=refs[j]%8
                for t in range(3):
                    x=h[candidate,local[k,t,1]]
                    if x!=a and x!=b and x!=c:
                        continue
                    y=h[candidate,local[k,t,2]]
                    z=h[candidate,local[k,t,3]]
                    if (y==a or y==b or y==c) and (z==a or z==b or z==c):
                        if x!=a or y!=b or z!=c:
                            raise ValueError("Identical quad vertices with inconsistent winding or diagonals")
                        if owner>=0:
                            raise ValueError("Quad has more than two owners")
                        owner=candidate
                        slot=local[k,t,0]
            if owner<0:
                exterior+=1
            elif owner<i:
                if neighbors[owner,slot]!=i:
                    raise ValueError("Nonreciprocal cell neighbors")
                components-=join(tree,i,owner)
            if owner>=0:
                for k in range(f):
                    if neighbors[i,k]==owner:
                        raise ValueError("Two distinct hexes share multiple faces")
            neighbors[i,f]=owner
    return exterior,components

@njit
def stars(h,neighbors,off,refs,local,peak):
    parts=np.empty(peak,np.int32)
    vertices=np.empty(3*peak,np.int32)
    loops=np.empty(3*peak,np.int32)
    degree=np.empty(3*peak,np.int32)
    boundary=0
    twice_edges=0
    for i in range(len(off)-1):
        start=off[i]
        nt=off[i+1]-start
        nv=0
        free=0
        connected=nt
        for a in range(nt):
            parts[a]=a
        # Each hex corner cuts a triangle in the link of i. Each incident hex edge gives a link vertex.
        for a in range(nt):
            code=refs[start+a]
            cell,k=code//8,code%8
            for r in range(3):
                p=h[cell,local[k,r,1]]
                q=h[cell,local[k,r,3]]
                u=0
                while u<nv and vertices[u]!=p:
                    u+=1
                if u==nv:
                    vertices[nv],loops[nv],degree[nv]=p,nv,0
                    nv+=1
                v=0
                while v<nv and vertices[v]!=q:
                    v+=1
                if v==nv:
                    vertices[nv],loops[nv],degree[nv]=q,nv,0
                    nv+=1
                other=neighbors[cell,local[k,r,0]]
                if other<0:
                    free+=1
                    degree[u]+=1
                    degree[v]+=1
                    join(loops,u,v)
                elif other>cell:
                    b=0
                    while b<nt and refs[start+b]//8!=other:
                        b+=1
                    if b==nt:
                        raise ValueError("Missing cell in point incidence")
                    connected-=join(parts,a,b)
        if connected!=1:
            raise ValueError("Disconnected vertex star: contact through an edge or point")
        if (3*nt+free)%2 or nv-(3*nt+free)//2+nt!=(1 if free else 2):
            raise ValueError("Invalid vertex link Euler characteristic")
        if free:
            boundary+=1
            cycles=0
            for r in range(nv):
                if degree[r] and degree[r]!=2:
                    raise ValueError("Boundary edge is nonmanifold")
                if degree[r] and loops[r]==r:
                    cycles+=1
            if cycles!=1:
                raise ValueError("Point has multiple boundary cycles")
        twice_edges+=nv
    return boundary,twice_edges//2

def check(h,n_points,expected_components=1,expected_neighbors=None,scratch=None):
    """Return counts after a complete combinatorial check; negative neighbor ids represent boundaries."""
    if h.ndim!=2 or h.shape[1]!=8 or not len(h) or h.dtype.kind not in "iu":
        raise ValueError("Use a nonempty zero-based integer HEX8 array")
    if not 8<=n_points<2**31 or len(h)*8>=2**31:
        raise ValueError("Use wider incidence indexing or a partitioned check at this size")
    if not h.dtype.isnative or h.dtype.kind=="u":
        if h.max()>=n_points:
            raise ValueError("Invalid node")
        h=h.astype(np.int32)
    n_points=int(n_points)
    if scratch is None:
        return _run(h,n_points,expected_components,expected_neighbors,
                    np.empty(n_points+1,np.int32),np.empty(len(h)*8,np.int32),np.empty((len(h),6),np.int32))
    if not Path(scratch).is_dir() or shutil.disk_usage(scratch).free<4*(n_points+1+14*len(h)):
        raise ValueError("Insufficient disk workspace for the three mappings")
    with TemporaryDirectory(prefix="hex-topo-",dir=scratch) as path:
        maps=[]
        try:
            for j,sz in enumerate([(n_points+1,),(len(h)*8,),(len(h),6)]):
                maps.append(np.memmap(Path(path)/str(j),np.int32,mode="w+",shape=sz))
            return _run(h,n_points,expected_components,expected_neighbors,*maps)
        finally:
            for a in maps:
                a._mmap.close()

def _run(h,n_points,expected_components,expected_neighbors,off,refs,nb):
    peak=incident(h,int(n_points),off,refs)
    tab=local_table()
    b,components=pair(h,nb,off,refs,tab)
    if components!=expected_components:
        raise ValueError(f"Found {components} fluid components, expected {expected_components}")
    if expected_neighbors is not None:
        if expected_neighbors.shape!=nb.shape:
            raise ValueError("Incorrect neighbor table dimensions")
        for i in range(0,len(h),250000):
            sl=slice(i,i+250000)
            if not np.array_equal(nb[sl],np.maximum(expected_neighbors[sl],-1)):
                raise ValueError(f"Computed connectivity disagrees with supplied neighbor table near row {i}")
    boundary_points,edges=stars(h,nb,off,refs,tab,peak)
    f=(6*len(h)+b)//2
    return dict(nodes=n_points,cells=len(h),components=components,interior_quads=f-b,boundary_quads=b,
                edges=edges,mesh_euler=n_points-edges+f-len(h),boundary_points=boundary_points,
                interior_points=n_points-boundary_points,peak_incident_cells=int(peak))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cells",type=Path)
    p.add_argument("--nodes",type=int,required=True)
    p.add_argument("--components",type=int,default=1)
    p.add_argument("--neighbors",type=Path)
    p.add_argument("--scratch",type=Path,help="Optional existing folder for disposable disk-backed incidence and neighbor arrays")
    a=p.parse_args()
    load=lambda f:np.load(f,mmap_mode="r",allow_pickle=False)
    print(json.dumps(check(load(a.cells),a.nodes,a.components,None if not a.neighbors else load(a.neighbors),a.scratch),indent=2))

