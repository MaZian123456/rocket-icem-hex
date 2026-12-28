#!/usr/bin/env python3
"""Independent finite-volume geometry check on a supported binary64 HEX8 MSH.
Uses outward face area, an area-weighted quad centroid, six pyramids and both orthogonality tests.
Validate conventions against the target solver. Use msh_audit.py as well for Jacobians and manifold checks.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
from hexcheck import FACES
from msh_audit import read_header, rebuild, need, njit

@njit
def sub(a,b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]

@njit
def add(a,b):
    return a[0]+b[0], a[1]+b[1], a[2]+b[2]

@njit
def times(a,t):
    return a[0]*t, a[1]*t, a[2]*t

@njit
def dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

@njit
def cross(a,b):
    return a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]

@njit
def normal(p,f):
    # FACES points inward. Reverse the second diagonal for outward area.
    return times(cross(sub(p[FACES[f,2]],p[FACES[f,0]]),sub(p[FACES[f,1]],p[FACES[f,3]])),.5)

@njit
def face_centre(p,f):
    m=times(add(add(p[FACES[f,0]],p[FACES[f,1]]),add(p[FACES[f,2]],p[FACES[f,3]])),.25)
    w=0.
    total=(0.,0.,0.)
    for j in range(4):
        a,b=p[FACES[f,j]],p[FACES[f,(j+1)%4]]
        c=cross(sub(a,m),sub(b,m))
        area=np.sqrt(dot(c,c))
        total=add(total,times(add(a,b),area))
        w+=area
    if w<=0.:
        raise ValueError("Zero area quadrilateral")
    return times(add(m,times(total,1./w)),1./3.)

@njit
def cosine(a,b):
    den=np.sqrt(dot(a,a)*dot(b,b))
    if den<=0.:
        raise ValueError("Zero normal or zero centre separation")
    return min(1.,dot(a,b)/den)

@njit
def cell_values(x,h,centres):
    p=np.empty((8,3))
    faces=np.empty((6,3))
    normals=np.empty((6,3))
    result=np.empty((len(h),3))
    for i in range(len(h)):
        mid=(0.,0.,0.)
        for k in range(8):
            mid=add(mid,x[h[i,k]])
        mid=times(mid,.125)
        for k in range(8):
            for j in range(3):
                p[k,j]=x[h[i,k],j]-mid[j]
        total=0.
        moment=(0.,0.,0.)
        for f in range(6):
            t,n=face_centre(p,f),normal(p,f)
            for j in range(3):
                faces[f,j]=t[j]
                normals[f,j]=n[j]
            weight=dot(t,n)
            total+=weight
            moment=add(moment,times(t,weight))
        if total<=0.:
            raise ValueError("Nonpositive finite-volume cell. Check oriented loops and hexcheck before quality.")
        c=times(moment,.75/total)
        for j in range(3):
            centres[i,j]=mid[j]+c[j]
        centres[i,3]=total/3.
        q=1.
        d=vmin=1.e100
        for f in range(6):
            u=sub(faces[f],c)
            a=normals[f]
            q=min(q,cosine(a,u))
            w=dot(a,u)
            vmin=min(vmin,w/3.)
            d=min(d,w/np.sqrt(dot(a,a)))
        centres[i,4]=q
        if d<=0.:
            raise ValueError("Nonpositive face depth at volume centroid")
        radius=0.
        for k in range(8):
            u=sub(p[k],c)
            radius=max(radius,dot(u,u))
        result[i,0]=total/3.
        result[i,1]=vmin
        result[i,2]=np.sqrt(radius)/d
    return result

@njit
def pairs(x,h,nei,centres,start):
    scores=np.empty((len(h),3))
    p=np.empty((8,3))
    for row in range(len(h)):
        i=start+row
        for k in range(8):
            for j in range(3):
                p[k,j]=x[h[row,k],j]
        q=1.
        jump=1.
        for f in range(6):
            b=nei[row,f]
            if b<0:
                continue
            q=min(q,cosine(normal(p,f),sub(centres[b],centres[i])))
            jump=max(jump,centres[b,3]/centres[i,3],centres[i,3]/centres[b,3])
        scores[row,0]=min(q,centres[i,4])
        scores[row,1]=q
        scores[row,2]=jump
    return scores

def finite_volume(points,cells,neighbors,scratch,chunk=50000,progress=None):
    """Requires the canonical HEX8 order and verified adjacency. Temporary array needs 40 bytes per cell."""
    need(cells.shape==(len(cells),8) and neighbors.shape==(len(cells),6) and len(cells)>0 and chunk>0,"Bad shapes")
    need(points.shape==(len(points),3) and len(points)>=8,"Expected N by 3 points")
    need(shutil.disk_usage(scratch).free>=40*len(cells),"No room for the volume-centre map")
    results={}
    def record(name,values,start,lower=True):
        need(np.isfinite(values).all(),f"Nonfinite {name} near cell {start+1}")
        idx=int(values.argmin() if lower else values.argmax())
        v=float(values[idx])
        if name not in results or (v<results[name]["value"] if lower else v>results[name]["value"]):
            results[name]={"value":v,"cell_1based":start+idx+1}
    with tempfile.TemporaryDirectory(dir=scratch,prefix="hex-fv-") as directory:
        c=np.memmap(Path(directory)/"centres",mode="w+",dtype=np.float64,shape=(len(cells),5))
        try:
            for i in range(0,len(cells),chunk):
                sl=slice(i,i+chunk)
                h=cells[sl]
                need(h.min()>=0 and h.max()<len(points),"Invalid point index")
                z=cell_values(points,h,c[sl])
                record("min_volume",z[:,0],i)
                record("min_pyramid",z[:,1],i)
                record("max_radius_to_face_depth",z[:,2],i,False)
                record("min_face_cosine",c[sl,4],i)
                need(np.isfinite(c[sl]).all(),"Invalid volume centre")
            if progress:
                progress("Computed cell centres and signed pyramids")
            total=0.
            below={u:0 for u in (.1,.2,.3,1./3.,.5,.8)}
            for i in range(0,len(cells),chunk):
                sl=slice(i,i+chunk)
                n=neighbors[sl]
                need(n.dtype.kind=="i" and n.max()<len(cells),"Invalid neighbor index")
                z=pairs(points,cells[sl],n,c,i)
                record("min_orthogonality",z[:,0],i)
                record("min_neighbor_cosine",z[:,1],i)
                record("max_volume_jump",z[:,2],i,False)
                total+=float(z[:,0].sum())
                for u in below:
                    below[u]+=int((z[:,0]<u).sum())
            for result in results.values():
                result["centre"]=c[result["cell_1based"]-1,:3].tolist()
            results["mean_orthogonality"]=total/len(cells)
            results["below"]={f"{u:.9g}":v for u,v in below.items()}
            results["cells"]=len(cells)
            return results
        finally:
            c._mmap.close()

def from_file(file,scratch,reserve_gib=1.,progress=None):
    h=read_header(file)
    need(np.isfinite(reserve_gib) and reserve_gib>=0,"Invalid reserve")
    with rebuild(h,scratch,reserve=reserve_gib*2**30+40*h.cells,progress=progress) as (p,c,n,_):
        result=finite_volume(p,c,n,scratch,progress=progress)
        result["length_unit"]="m"
        result["volume_unit"]="m3"
        return result

def main():
    import sys
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file",type=Path)
    ap.add_argument("--scratch",required=True,type=Path)
    ap.add_argument("--reserve-gib",type=float,default=1.)
    ap.add_argument("--min-oq",type=float,default=0.)
    a=ap.parse_args()
    need(0.<=a.min_oq<1.,"Specify an orthogonality limit in [0,1)")
    result=from_file(a.file,a.scratch,a.reserve_gib,lambda x: print(x,file=sys.stderr,flush=True))
    print(json.dumps(result,indent=2,allow_nan=False))
    if result["min_orthogonality"]["value"]<=a.min_oq:
        raise SystemExit(1)

if __name__=="__main__":
    main()

