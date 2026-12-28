"""Offline preview adapter for a natively read-back CGNS HEXA_8 mesh.

Pass coordinates in metres, zero-based CGNS cells, and a checked reciprocal
neighbour table in hexcheck.FACES order. Supply boundary loops in *inward*
order as in a Fluent owner face. For an outward QUAD_4 use [:, [0,3,2,1]].
This is an array adapter. Never infer CGNS numbering, units or zone parents.
The caller must first verify that all input arrays belong to the named file.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
from types import SimpleNamespace
import numpy as np
from msh_audit import njit, file_stamp
from mesh_planes import STRIDE, TOL, mesh_kind
from hexcheck import FACES

PAGE = 65536

@njit
def _counts(nei):
    counts=np.zeros((len(nei)+PAGE-1)//PAGE+1,np.int64)
    for i in range(len(nei)):
        n=0
        for face in range(6):
            j=nei[i,face]
            if j>=len(nei) or j==i:
                raise ValueError("Invalid neighbour table")
            n+=int(j>i)
        counts[1+i//PAGE]+=n
    return np.cumsum(counts)

@njit
def _fetch(cells,nei,first,skip,count):
    # Visit each interior face once, in order of smaller owner and local face.
    out=np.empty((count,4),np.int32)
    a=0
    for i in range(first,len(cells)):
        for face in range(6):
            if nei[i,face]<=i: continue
            if skip:
                skip-=1
                continue
            for k in range(4):
                out[a,k]=cells[i,FACES[face,k]]+1
            a+=1
            if a==count: return out
    raise ValueError("Incomplete internal face window")

class Interior:
    def __init__(self,cells,nei):
        self.h=cells
        self.n=nei
        self.index=_counts(nei)

    def __len__(self):
        return int(self.index[-1])

    def __getitem__(self,key):
        if not isinstance(key,slice) or key.step not in (None,1):
            raise ValueError("Supply a face interval")
        a,b,_=key.indices(len(self))
        if b<=a: return np.empty((0,4),np.int32)
        j=int(np.searchsorted(self.index,a,side="right"))-1
        return _fetch(self.h,self.n,PAGE*j,int(a-self.index[j]),b-a)

class HexSource:
    def __init__(self,cgns,points_m,cells,nei,boundaries):
        self.path=Path(cgns)
        self.stamp=file_stamp(self.path)
        if self.path.suffix.lower()!=".cgns":
            raise ValueError("Expected a CGNS source")
        if (points_m.ndim!=2 or points_m.shape[1]!=3 or points_m.dtype!=np.float64 or
            not 0<len(points_m)<2**31 or cells.shape!=(len(cells),8) or
            cells.dtype.kind not in "iu" or not len(cells) or
            nei.shape!=(len(cells),6) or nei.dtype.kind!="i"):
            raise ValueError("Need double coordinates, eight-node cells and signed neighbours")
        self.points_m=points_m
        self.xyz=0   # no random coordinate-file access in this embedded format
        self.nodes=len(points_m)
        self.cells=len(cells)
        self.zones=[]
        self._faces={}
        self.faces=0
        def add(name,kind,q):
            i=len(self.zones)+1
            if not name or any(s.name==name for s in self.zones):
                raise ValueError("Expected distinct zone names")
            self.zones.append(SimpleNamespace(name=name,ident=i,kind=kind,offset=0,count=len(q)))
            self._faces[i]=q
            self.faces+=len(q)
        add("interior","interior",Interior(cells,nei))
        for name,kind,q in boundaries:
            if (q.shape!=(len(q),4) or q.dtype.kind not in "iu" or not len(q)
                    or q.min()<0 or q.max()>=len(points_m) or kind=="interior"):
                raise ValueError("Bad boundary "+name)
            add(name,kind,np.ascontiguousarray(q,dtype=np.int32)+1)
        if self.faces+self.zones[0].count!=6*self.cells:
            raise ValueError("Boundary face count does not close the HEX8 domain")

    def face_array(self,z):
        return self._faces[z.ident]

    def fingerprint(self):
        # The preview displays only embedded sections. No MSH layout is assumed.
        digest=hashlib.sha256()
        with self.path.open("rb") as fp:
            for block in iter(lambda:fp.read(1<<23),b""):
                digest.update(block)
        if file_stamp(self.path)!=self.stamp: raise ValueError("Source changed during hash")
        return dict(bytes=self.stamp[0],points=self.nodes,start=0,stride=STRIDE,eps=TOL,
                    sample=[],digest=digest.hexdigest(),hashScope="whole-file",
                    zones=[[0,z.count,mesh_kind(z)] for z in self.zones])

def test():
    h=np.arange(40,dtype=np.int32).reshape(5,8)
    n=np.full((5,6),-1,"i4")
    n[0,1]=1;n[1,0]=0;n[1,1]=4;n[4,0]=1;n[3,3]=4;n[4,2]=3
    view=Interior(h,n)
    want=np.vstack((h[0,FACES[1]],h[1,FACES[1]],h[3,FACES[3]]))+1
    assert len(view)==3 and np.array_equal(view[:],want)
    assert np.array_equal(view[1:4],want[1:]) and not len(view[5:])
    h=np.arange(8*(PAGE+10),dtype=np.int32).reshape(-1,8)
    n=np.full((len(h),6),-1,"i4")
    n[:-1,1]=np.arange(1,len(h));n[1:,0]=np.arange(len(h)-1)
    view=Interior(h,n)
    assert np.array_equal(view[PAGE-1:PAGE+4],h[PAGE-1:PAGE+4,FACES[1]]+1)
    print("Interior face windows passed")

if __name__=="__main__":
    test()
