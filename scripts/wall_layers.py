"""Report near-wall layer thicknesses and adjacent growth ratios from a supported Fluent MSH.
Trace across opposite HEX8 faces, recomputing the entry normal on each step.
Later steps can leave a prescribed wall layer. The results are diagnostics, not a y+ estimate.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json
import numpy as np
from hexcheck import FACES, OPP, dot
from msh_audit import read_header, rebuild, need

def trace(x,h,neighbors,wall,depth,chunk=50000):
    """Use after orientation and topology checks. Input owner and face ids are zero-based."""
    need(isinstance(depth,int) and depth>=2 and chunk>0,"Use at least two layers and a positive chunk")
    need(wall is not None and len(wall)>0 and wall.shape==(len(wall),2) and wall.dtype.kind in "iu",
         "Expected selected (owner, entry face) rows")
    need(neighbors.shape==(len(h),6) and neighbors.dtype.kind=="i","Invalid signed neighbour array")
    need(wall.min()>=0 and wall[:,0].max()<len(h) and wall[:,1].max()<6,"Wall id out of bounds")
    need((neighbors[wall[:,0],wall[:,1]]<0).all(),"An input wall is interior")
    height=np.full((len(wall),depth),np.nan)
    for start in range(0,len(wall),chunk):
        own,side=wall[start:start+chunk].astype(np.int64).T
        idx=np.arange(len(own))
        history=np.full((len(own),depth),-1,np.int64)
        for k in range(depth):
            if not len(own):
                break
            need(not (history[idx,:k]==own[:,None]).any(),"Layer path re-entered a cell")
            history[idx,k]=own
            near=np.asarray(x[h[own[:,None],FACES[side]]],dtype=np.float64)
            far=np.asarray(x[h[own[:,None],OPP[side]]],dtype=np.float64)
            n=np.cross(near[:,2]-near[:,0],near[:,3]-near[:,1])
            area=np.sqrt(dot(n,n))
            need((area>0).all(),"Zero entry-face area vector")
            step=dot((far-near).mean(1),n)/area
            need(np.isfinite(step).all() and (step>0).all(),"Nonpositive or nonfinite normal layer height")
            height[start+idx,k]=step
            if k+1==depth:
                break
            nxt=neighbors[own,side^1]
            valid=nxt>=0
            need((nxt<len(h)).all(),"Neighbour index out of bounds")
            hit=neighbors[nxt[valid]]==own[valid,None]
            need((hit.sum(1)==1).all(),"Expected a unique reciprocal face")
            idx,own,side=idx[valid],nxt[valid],hit.argmax(1)
    return height

def report(x,h,wall,height):
    def stats(values,ratio):
        good=np.flatnonzero(np.isfinite(values))
        if not len(good):
            return dict(count=0,missing=len(values))
        a=values[good]
        j=good[a.argmax()]
        cell,local=wall[j]
        centre=x[h[cell,FACES[local]]].mean(0)
        data=dict(count=len(good),missing=len(values)-len(good),
                  max_at_wall_owner_1based=int(cell)+1,wall_centre=centre.tolist())
        data.update({n:float(q) for n,q in zip(["min","p01","p50","p95","p99","max"],
                                              np.percentile(a,[0,1,50,95,99,100]))})
        if ratio:
            data.update(above_2=int((a>2).sum()),above_3=int((a>3).sum()),below_half=int((a<.5).sum()))
        return data
    return dict(first=stats(height[:,0],False),
                ratios=[stats(height[:,k]/height[:,k-1],True) for k in range(1,height.shape[1])])

def scan(file,scratch,walls,depth=3,reserve_gib=1.,progress=None):
    info=read_header(file)
    names=set(walls)
    need(names and len(names)==len(walls),"Supply distinct physical wall names")
    with rebuild(info,scratch,names,False,reserve_gib*2**30,progress) as (x,h,nei,wall):
        a=trace(x,h,nei,wall,depth)
        result=dict(unit="m",all_walls=report(x,h,wall,a),zones={})
        i=0
        for z in info.zones:
            if z.name in names:
                sl=slice(i,i+z.count)
                result["zones"][z.name]=report(x,h,wall[sl],a[sl])
                i+=z.count
        need(i==len(wall),"Wall count mismatch")
        return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--walls",nargs="+",required=True)
    p.add_argument("--scratch",type=Path,required=True)
    p.add_argument("--depth",type=int,default=3)
    p.add_argument("--reserve-gib",type=float,default=1.)
    a=p.parse_args()
    print(json.dumps(scan(a.file,a.scratch,a.walls,a.depth,a.reserve_gib),indent=2,allow_nan=False))

