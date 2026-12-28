#!/usr/bin/env python3
"""Read a closed set of exterior zones directly from classic binary64 Fluent MSH.
Inspect real QUAD_4 edge neighbours and localize bad strips without a volume rebuild.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from msh_audit import file_stamp, read_header
from outer_transition import measure, summarize

def strips(points, quads, metrics, adjacency, groups, zones, face_ids, limit, top):
    """Join flagged faces across real common edges. Return counts and bounded details."""
    width=metrics["width_jump"]
    area=metrics["area_jump"]
    worst=np.maximum(width,area)
    bad=worst>limit
    ids=np.flatnonzero(bad)
    by_zone={}
    for i,name in enumerate(zones):
        mask=groups==i
        by_zone[name]=dict(total=int(mask.sum()),width=int(np.count_nonzero(mask & (width>limit))),
                           area=int(np.count_nonzero(mask & (area>limit))),
                           either=int(np.count_nonzero(mask & bad)))
    seen=np.zeros(len(quads),bool)
    parts=[]
    for seed in ids:
        if seen[seed]:
            continue
        seen[seed]=True
        members=[int(seed)]
        for face in members:
            for mate in adjacency[face]:
                j=int(mate)//4
                if bad[j] and not seen[j]:
                    members.append(j)
                    seen[j]=True
        i=members[int(worst[members].argmax())]
        parts.append((len(members),float(worst[i]),i,members))
    if np.count_nonzero(seen)!=len(ids):
        raise ValueError("Flagged quad traversal lost a face")
    # Report the largest and the highest-ratio groups even when they differ.
    largest=sorted(range(len(parts)),key=lambda k:(-parts[k][0],-parts[k][1]))[:top]
    highest=sorted(range(len(parts)),key=lambda k:(-parts[k][1],-parts[k][0]))[:top]
    selected=[]
    for k in dict.fromkeys(largest+highest):
        count,peak,i,members=parts[k]
        xyz=points[quads[members]].reshape(-1,3)
        z=[zones[j] for j in np.unique(groups[members])]
        near=adjacency[i]//4
        selected.append(dict(faces=count,ratio=peak,zones=z,min_m=xyz.min(0).tolist(),max_m=xyz.max(0).tolist(),
                             peak_face_1based=int(face_ids[i]),width=float(width[i]),area=float(area[i]),
                             centre_m=points[quads[i]].mean(0).tolist(),
                             adjacent_faces_1based=face_ids[near].tolist()))
    return dict(limit=limit,faces=int(len(ids)),components=len(parts),by_zone=by_zone,
                largest_faces=max((p[0] for p in parts),default=0),examples=selected)

def inspect(path, zones, limit=6., top=5):
    if isinstance(zones,str):
        raise ValueError("Pass a sequence of exterior names")
    zones=list(zones)
    if not zones or len(set(zones))!=len(zones) or not all(isinstance(x,str) and x for x in zones):
        raise ValueError("Use distinct nonempty zone names")
    if not np.isfinite(limit) or limit<1 or not isinstance(top,int) or top<0:
        raise ValueError("Require a finite limit >= 1 and a nonnegative integer example count")
    info=read_header(path)
    table={z.name:z for z in info.zones if z.kind!="interior"}
    missing=set(zones)-table.keys()
    if missing:
        raise ValueError("Not an exterior zone: "+", ".join(sorted(missing)))
    n=sum(table[z].count for z in zones)
    q=np.empty((n,4),np.int32)
    g=np.empty(n,np.int32)
    f=np.empty(n,np.int64)
    head=0
    with info.path.open("rb") as file:
        for i,key in enumerate(zones):
            z=table[key]
            file.seek(z.offset)
            for j in range(0,z.count,100000):
                size=min(z.count-j,100000)
                rows=np.fromfile(file,dtype="<i4",count=6*size)
                if len(rows)!=6*size:
                    raise ValueError("Truncated zone "+key)
                rows=rows.reshape(-1,6)
                if (np.any(rows[:,5]!=0) or np.any(rows[:,4]<1) or np.any(rows[:,4]>info.cells)
                    or np.any(rows[:,:4]<1) or np.any(rows[:,:4]>info.nodes)):
                    raise ValueError("Invalid boundary connectivity in "+key)
                s=slice(head,head+size)
                q[s]=rows[:,:4]-1
                g[s]=i
                f[s]=np.arange(z.start+j,z.start+j+size)
                head+=size
    x=np.memmap(info.path,mode="r",dtype="<f8",offset=info.xyz,shape=(info.nodes,3))
    fields,adj=measure(x,q)
    details=summarize(x,q,fields,adj,g)
    bands=strips(x,q,fields,adj,g,zones,f,limit,top)
    del x
    if file_stamp(info.path)!=info.stamp:
        raise ValueError("MSH changed during inspection")
    return dict(unit="m",group_order=zones,metrics=details,flagged=bands)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("file",type=Path)
    ap.add_argument("--zones",nargs="+",required=True,help="Complete closed boundary, including both caps.")
    ap.add_argument("--limit",type=float,default=6.,help="Locate width or area jumps strictly above this value.")
    ap.add_argument("--top",type=int,default=5,help="Keep the union of the largest and highest-ratio groups.")
    opt=ap.parse_args()
    print(json.dumps(inspect(opt.file,opt.zones,opt.limit,opt.top),allow_nan=False,indent=2))

