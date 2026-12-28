"""Check named through-passages by opposite-face walks in an indexed HEX8 stack.
Requires face order i-, i+, j-, j+, k-, k+. Each cross-section is supplied independently.
"""
from __future__ import annotations
import numpy as np
from mapped import need
from hexcheck import FACES

def trace(A,entry,exit_faces,max_steps,*,open_entry=True,open_exit=True):
    """Rows in each interface table are [owner INSIDE passage, side]. Count every entrance quad.
    Use only when the intended stack has one-to-one lines from entry to exit.
    """
    def read(table):
        t=np.asarray(table)
        need(t.ndim==2 and t.shape[1]==2 and t.dtype.kind in "iu" and len(t)>0,"Use a nonempty integer interface")
        c,f=t.astype(np.int64).T
        need(c.min()>=0 and c.max()<len(A.hex) and f.min()>=0 and f.max()<6,"Invalid section index")
        key=6*c+f
        need(len(np.unique(key))==len(t),"Duplicated section face")
        return c,f,key
    current,side,source=read(entry)
    final,ends,dest=read(exit_faces)
    need(max_steps>0 and len(dest)==len(source) and not len(np.intersect1d(source,dest)),"Expected matching, distinct sections")
    if open_entry:
        need((A.nei[current,side]>=0).all(),"Inlet is capped or disconnected")
    if open_exit:
        need((A.nei[final,ends]>=0).all(),"Exit is capped or disconnected")
    ordered=np.sort(dest)
    reached=[]
    seen=np.zeros(len(A.hex),bool)
    n=len(source)
    counts=np.zeros(n,int)
    active=np.arange(n)
    for _ in range(max_steps):
        need(len(current)==len(np.unique(current)) and not seen[current].any(),"Stack merges or returns to a visited cell")
        seen[current]=True
        counts[active]+=1
        out=side^1
        k=6*current+out
        hit=ordered[np.minimum(np.searchsorted(ordered,k),n-1)]==k
        reached.extend(k[hit].tolist())
        active=active[~hit]
        if not len(active):
            break
        c,f=current[~hit],out[~hit]
        nxt=A.nei[c,f]
        need((nxt>=0).all(),"A wall or unpaired face closes the passage")
        matches=A.nei[nxt]==c[:,None]
        need((matches.sum(axis=1)==1).all(),"Opposite neighbor is missing or ambiguous")
        side=matches.argmax(1)
        q=A.hex[c[:,None],FACES[f]]
        r=A.hex[nxt[:,None],FACES[side][:,::-1]]
        wound=np.zeros(len(c),bool)
        for shift in range(4):
            wound|=(q==np.roll(r,shift,axis=1)).all(1)
        need(wound.all(),"Opposite cells disagree on face winding or point ids")
        current=nxt
    need(np.array_equal(np.sort(reached),ordered),"An entrance failed to reach its own aperture or exceeded the step bound")
    return dict(quads=n,visited=int(seen.sum()),min_steps=int(counts.min()),max_steps=int(counts.max()))

def section_for_block(A,b,face):
    """Find the oriented cross-section belonging to a specified chart in a mapped.assemble result."""
    from mapped import side
    sizes=[np.subtract(q.shape,1) for q in A.grids]
    n0=sum(int(np.prod(s)) for s in sizes[:b])
    c=np.arange(n0,n0+np.prod(sizes[b])).reshape(sizes[b])
    ids=side(c,face).ravel()
    return np.column_stack((ids,np.full(len(ids),face,int)))

