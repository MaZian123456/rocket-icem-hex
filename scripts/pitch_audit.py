"""Compare consecutive HEX8 layers across real internal quads.
Start at a named exterior zone and walk toward the model through opposite faces.
Match the four edges at their shared node IDs. Each interface contributes the
largest symmetric pitch ratio of its four pairs, plus thickness and volume ratios.
Coordinates provided to measure() retain their units. The MSH CLI uses metres.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json
import numpy as np
from hexcheck import FACES, OPP
from msh_audit import read_header, rebuild, need, njit
from fv_quality import sub, add, times, dot, cross, face_centre, normal

@njit
def _volume(x,h,cell,work):
    mid=(0.,0.,0.)
    for j in range(8):
        mid=add(mid,x[h[cell,j]])
    mid=times(mid,.125)
    for j in range(8):
        for k in range(3):
            work[j,k]=x[h[cell,j],k]-mid[k]
    v=0.
    for f in range(6):
        v+=dot(face_centre(work,f),normal(work,f))
    return v/3.

@njit
def _scan(x,h,n,bc,depth,axis,origin,box,vol,table):
    # Each iteration holds one incoming cell and its neighbor on the near side.
    seen=np.empty(depth,np.int64)
    work=np.empty((8,3))
    p=np.empty(4,np.int64)
    worst=np.zeros(16)
    for row in range(len(bc)):
        cell=bc[row,0]
        side=bc[row,1]
        outer=-1
        outface=-1
        outervol=0.
        for k in range(depth):
            if cell<0:
                break
            if cell>=len(h):
                raise ValueError("Out-of-range neighbor in HEX8 path")
            for m in range(k):
                if seen[m]==cell:
                    raise ValueError("Opposite-face walk re-entered a cell")
            seen[k]=cell
            for j in range(4):
                p[j]=h[cell,FACES[side,j]]
            if k:
                centre=times(add(add(x[p[0]],x[p[1]]),add(x[p[2]],x[p[3]])),.25)
                off=sub(centre,origin)
                s=off[axis]
                radius=np.sqrt(off[(axis+1)%3]**2+off[(axis+2)%3]**2)
                if box[0]<=s<=box[1] and box[2]<=radius<=box[3]:
                    nv=cross(sub(x[p[2]],x[p[0]]),sub(x[p[3]],x[p[1]]))
                    den=np.sqrt(dot(nv,nv))
                    if not den>0.:
                        raise ValueError("Zero shared-face normal")
                    hi=0.
                    ho=0.
                    largest=0.
                    outward=0.
                    inward=0.
                    inner_length=0.
                    outer_length=0.
                    node=-1
                    for j in range(4):
                        a=p[j]
                        u=h[cell,OPP[side,j]]
                        b=-1
                        for m in range(4):
                            if h[outer,OPP[outface,m]]==a:
                                b=h[outer,FACES[outface,m]]
                                break
                        if b<0:
                            raise ValueError("The shared faces do not have the same vertices")
                        di=sub(x[u],x[a])
                        do=sub(x[a],x[b])
                        hi+=dot(di,nv)
                        ho+=dot(do,nv)
                        li=np.sqrt(dot(di,di))
                        lo=np.sqrt(dot(do,do))
                        if not (li>0. and lo>0.):
                            raise ValueError("Zero pitch or nonfinite length")
                        inward=max(inward,li/lo)
                        outward=max(outward,lo/li)
                        r=max(li/lo,lo/li)
                        if r>largest:
                            largest=r
                            inner_length=li
                            outer_length=lo
                            node=a
                    vi=vol[cell] if len(vol) else _volume(x,h,cell,work)
                    vo=outervol if outervol>0. else (vol[outer] if len(vol) else _volume(x,h,outer,work))
                    if not (min(vi,vo,hi,ho)>0.):
                        raise ValueError("Nonpositive volume or common-normal thickness")
                    table[row,k-1,0]=largest
                    table[row,k-1,1]=max(hi/ho,ho/hi)
                    table[row,k-1,2]=max(vi/vo,vo/vi)
                    table[row,k-1,3]=s
                    table[row,k-1,4]=radius
                    table[row,k-1,5]=outward
                    table[row,k-1,6]=inward
                    if largest>worst[0]:
                        worst[0]=largest
                        worst[1]=row
                        worst[2]=k
                        worst[3]=cell
                        worst[4]=outer
                        worst[5]=node
                        worst[6]=inner_length
                        worst[7]=outer_length
                        worst[8]=hi/(4.*den)
                        worst[9]=ho/(4.*den)
                        worst[10]=vi
                        worst[11]=vo
                        for m in range(3):
                            worst[12+m]=centre[m]
                        worst[15]=radius
                    outervol=vi
                else:
                    outervol=0.
            outer=cell
            outface=side
            cell=n[cell,side^1]
            if cell>=0:
                if cell>=len(h):
                    raise ValueError("Out-of-range neighbor")
                count=0
                for j in range(6):
                    if n[cell,j]==outer:
                        side=j
                        count+=1
                if count!=1:
                    raise ValueError("Missing or ambiguous reciprocal face")
    return worst

def _summary(v):
    q=np.percentile(v,[50,95,99,99.9,100])
    return dict(zip(("p50","p95","p99","p999","max"),map(float,q)),
                over_1_5=int(np.sum(v>1.5)),over_2=int(np.sum(v>2.)),over_3=int(np.sum(v>3.)))

def measure(x,h,neighbors,starts,depth,axis=0,origin=(0.,0.,0.),
            window=(-np.inf,np.inf),radial=(0.,np.inf),volumes=None,chunk=16384,unit="input"):
    """Use validated zero-based connectivity, signed neighbor indices and (owner,entry) starts.
    Internal faces are evaluated in the specified axial and radial window using their centroid.
    depth counts cells, including the first boundary cell. A stop at another boundary is allowed.
    """
    need(isinstance(axis,(int,np.integer)), 'Axis index must be an integer')
    axis=int(axis)
    bc=np.asarray(starts)
    origin=np.asarray(origin,dtype=np.float64)
    limits=np.array([*window,*radial],dtype=np.float64)
    need(origin.shape==(3,) and np.isfinite(origin).all() and 0<=axis<=2,"Invalid coordinate frame")
    need(limits.shape==(4,) and limits[0]<=limits[1] and 0.<=limits[2]<=limits[3],"Invalid physical window")
    need(len(x)>0 and x.shape==(len(x),3) and h.shape==(len(h),8) and h.dtype.kind in "iu","Expected XYZ and HEX8")
    need(neighbors.shape==(len(h),6) and neighbors.dtype.kind=="i","Use a signed neighbor array")
    need(bc.shape==(len(bc),2) and len(bc)>0 and bc.dtype.kind in "iu","Empty or invalid owner table")
    need(isinstance(depth,int) and depth>=2 and chunk>0,"Use depth >= 2 and positive chunk")
    need(bc.min()>=0 and bc[:,0].max()<len(h) and bc[:,1].max()<6,"Invalid owner or face number")
    need(np.all(neighbors[bc[:,0],bc[:,1]]<0),"Expected boundary seeds")
    need(len(np.unique(bc[:,0].astype(np.int64)*6+bc[:,1]))==len(bc),"Duplicate boundary seeds")
    v=np.empty(0,dtype=float) if volumes is None else np.asarray(volumes)
    need(v.shape in ((0,),(len(h),)),"Invalid volume vector")
    cols=depth-1
    table=np.full((len(bc),cols,7),np.nan,dtype=np.float64)
    best=np.zeros(16)
    for a in range(0,len(bc),chunk):
        sl=slice(a,a+chunk)
        peak=_scan(x,h,neighbors,bc[sl].astype(np.int64),depth,axis,origin,limits,v,table[sl])
        if peak[0]>best[0]:
            best=peak
            best[1]+=a
    valid=~np.isnan(table[:,:,0])
    need(valid.any(),"No adjacent pairs selected. Increase depth or check axis, unit and physical window")
    for j in range(table.shape[2]):
        need(np.isfinite(table[:,:,j][valid]).all(),"Nonfinite measurement")
    ids=valid.any(1)
    peaks=np.max(np.where(valid,table[:,:,0],0.),axis=1)[ids]
    def number(a):
        return [float(q) if np.isfinite(q) else None for q in a]
    report=dict(unit=unit,axis="XYZ"[axis],origin=origin.tolist(),window=number(window),radial=number(radial),
                depth=depth,seeds=len(bc),columns=int(np.sum(ids)),pairs=int(valid.sum()),
                pitch=_summary(table[:,:,0][valid]),thickness=_summary(table[:,:,1][valid]),
                volume=_summary(table[:,:,2][valid]),column_peak=_summary(peaks),
                largest_outward=float(np.nanmax(table[:,:,5])),largest_inward=float(np.nanmax(table[:,:,6])),
                worst=dict(seed_zero_based=int(best[1]),interface=int(best[2]),inner_cell=int(best[3]),
                           outer_cell=int(best[4]),node=int(best[5]),xyz=x[int(best[5])].tolist(),
                           edge_in=float(best[6]),edge_out=float(best[7]),height_in=float(best[8]),
                           height_out=float(best[9]),volume_in=float(best[10]),volume_out=float(best[11]),
                           centre=best[12:15].tolist(),radius=float(best[15])),
                interfaces=[])
    for k in range(cols):
        t=table[valid[:,k],k]
        if len(t):
            report["interfaces"].append(dict(index=k+1,count=len(t),station=float(np.median(t[:,3])),
                     radius=float(np.median(t[:,4])),pitch=_summary(t[:,0]),
                     thickness=_summary(t[:,1]),volume=_summary(t[:,2])))
    w=report['worst']
    report['peak_line']=trace_line(x,h,neighbors,bc[w['seed_zero_based']],depth,w['interface'],w['node'])
    return report

def trace_line(x,h,n,start,depth,at,node):
    """Follow the winning edge in both directions, ordered from the boundary inwards."""
    c,f=map(int,start)
    rings=[h[c,FACES[f]].copy()]
    cells=[]
    for i in range(depth):
        need(0<=c<len(h) and c not in cells,"Broken HEX8 path")
        cells.append(c)
        a=h[c,FACES[f]]
        b=h[c,OPP[f]]
        d={int(u):int(v) for u,v in zip(a,b)}
        need(len(d)==4 and set(d)==set(rings[-1].tolist()),"Broken corner correspondence")
        rings.append(np.array([d[int(u)] for u in rings[-1]],np.int64))
        if i==depth-1:
            break
        prev=c
        c=int(n[c,f^1])
        if c<0:
            break
        need(c<len(h),"Out-of-range neighbor")
        faces=np.flatnonzero(n[c]==prev)
        need(len(faces)==1,"Ambiguous neighbor")
        f=int(faces[0])
    need(0<at<len(rings)-1,"Missing peak station")
    a=np.asarray(rings)
    pos=np.flatnonzero(a[at]==node)
    need(len(pos)==1,"Peak station corner mismatch")
    points=a[:,pos[0]]
    xyz=x[points]
    ds=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    return dict(order="from boundary inward",node_ids=points.tolist(),cells=cells,xyz=xyz.tolist(),
                lengths=ds.tolist(),peak_index=int(at))

def seeds(neighbors,zone,chunk=1000000):
    rows=[]
    for a in range(0,len(neighbors),chunk):
        c,f=np.nonzero(neighbors[a:a+chunk]==-1-zone.ident)
        if len(c):
            rows.append(np.column_stack((a+c,f)))
    need(sum(map(len,rows))==zone.count and rows,"Boundary count mismatch")
    return np.concatenate(rows,axis=0)

def from_file(path,scratch,zone,depth,reserve_gib=1.,**kwargs):
    header=read_header(path)
    faces=[z for z in header.zones if z.name==zone and z.kind!="interior"]
    need(len(faces)==1,"Select one named exterior zone")
    with rebuild(header,Path(scratch),(),False,reserve_gib*2**30) as (x,h,nei,_):
        return measure(x,h,nei,seeds(nei,faces[0]),depth,unit="m",**kwargs)

def from_plan(path,scratch,regions,reserve_gib=1.,progress=None,*,expansion=False):
    """Reuse one MSH reconstruction. Each region accepts zone, depth, axis, origin, window, radial."""
    need(isinstance(regions,dict) and bool(regions),"A nonempty object of named regions is required")
    need(np.isfinite(reserve_gib) and reserve_gib>=0.,"Invalid disk reserve")
    header=read_header(path)
    results={}
    with rebuild(header,Path(scratch),(),False,reserve_gib*2**30,progress) as (x,h,nei,_):
        seen={}
        for label,options in regions.items():
            opts=dict(options)
            zone=opts.pop("zone")
            if zone not in seen:
                rows=[z for z in header.zones if z.name==zone and z.kind!="interior"]
                need(len(rows)==1,"Select one named exterior zone")
                seen[zone]=seeds(nei,rows[0])
            axis=opts.pop("axis","X")
            if axis not in ("X","Y","Z"):
                raise ValueError("Use X, Y or Z for the longitudinal axis")
            need(set(opts)<=set(("depth","window","radial","origin")) and "depth" in opts,
                 "Unknown key or missing depth")
            a=measure(x,h,nei,seen[zone],unit="m",axis="XYZ".index(axis),**opts)
            results[label]=dict(zone=zone,**a)
            if progress:
                progress(f"{label}   {a['columns']} columns   peak {a['pitch']['max']:.6g}")
        if expansion:
            from hex_expansion import measure as full_field
            seen.clear()
            return {"regions":results,"expansion":full_field(x,h,nei)}
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("--scratch",type=Path,required=True)
    pair=parser.add_mutually_exclusive_group(required=True)
    pair.add_argument("--zone")
    pair.add_argument("--plan",type=Path)
    parser.add_argument("--expansion",action="store_true",help="With --plan, also check all internal faces using the same reconstruction.")
    parser.add_argument("--depth",type=int)
    parser.add_argument("--axis",choices=["X","Y","Z"],default="X")
    parser.add_argument("--origin",nargs=3,type=float,default=[0.,0.,0.])
    parser.add_argument("--window",nargs=2,type=float,default=[-np.inf,np.inf])
    parser.add_argument("--radial",nargs=2,type=float,default=[0.,np.inf])
    parser.add_argument("--reserve-gib",type=float,default=1.)
    a=parser.parse_args()
    if not np.isfinite(a.reserve_gib) or a.reserve_gib<0:
        parser.error("Invalid disk reserve")
    if a.plan is None:
        if a.expansion:
            parser.error("Use --expansion with --plan")
        if not a.depth or a.depth<2:
            parser.error("Use --depth >= 2 with --zone")
        output=from_file(a.file,a.scratch,a.zone,a.depth,a.reserve_gib,axis="XYZ".index(a.axis),
                         origin=a.origin,window=a.window,radial=a.radial)
    else:
        if (a.depth is not None or a.axis!="X" or a.origin!=[0.,0.,0.] or
                a.window!=[-np.inf,np.inf] or a.radial!=[0.,np.inf]):
            parser.error("Specify depth and coordinates inside the plan")
        output=from_plan(a.file,a.scratch,json.loads(a.plan.read_text(encoding="utf-8-sig")),a.reserve_gib,expansion=a.expansion)
    print(json.dumps(output,indent=2,allow_nan=False))
if __name__=="__main__":
    main()
