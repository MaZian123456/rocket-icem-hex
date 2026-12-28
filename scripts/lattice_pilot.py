"""Small 3-by-2 rectangular lattice with a surrounding bypass. Counts passage quads independently.
The rotated coordinates demonstrate a local fin-aligned frame. No vehicle assembly is assumed.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from mapped import assemble,side,need
from hexcheck import audit
from passages import trace,section_for_block

def grid_fin(angle=20.,h=.25):
    # Local i = Y, j = Z, k = streamwise X. The three slabs are upstream, grid and downstream.
    widths=([4,2,10,2,10,2,10,2,4],[4,2,10,2,10,2,4],[5,7,5])
    count=[len(t) for t in widths]
    edges=[(np.r_[0,np.cumsum(t)]-sum(t)/2)*h for t in widths]
    active={}
    openings=[]
    for k in range(count[2]):
        for j in range(count[1]):
            for i in range(count[0]):
                hole=(i in (2,4,6) and j in (2,4))
                outside=i in (0,count[0]-1) or j in (0,count[1]-1)
                if k==1 and not (hole or outside):
                    continue
                if k==1 and hole:
                    openings.append(len(active))
                active[(i,j,k)]=len(active)
    a=np.deg2rad(angle)
    R=np.array([[np.cos(a),-np.sin(a),0.],[np.sin(a),np.cos(a),0.],[0.,0.,1.]])
    patches=[]
    tags=[]
    links=[]
    for pos,b in active.items():
        coords=[np.linspace(edges[d][s],edges[d][s+1],widths[d][s]+1)for d,s in enumerate(pos)]
        x,z,y=np.meshgrid(coords[2],coords[1],coords[0],indexing="ij")
        patches.append(np.stack([x,y,z],axis=-1)@R.T)
        zones=[]
        for f in range(6):
            axis=f//2
            q=list(pos)
            q[axis]+=1 if f%2 else -1
            neighbor=active.get(tuple(q))
            if neighbor is not None:
                zones.append(None)
                if f%2:
                    links.append((b,f,neighbor,f-1))
            elif not 0<=q[axis]<count[axis]:
                zones.append(("PORT_A" if f==4 else "PORT_B") if axis==2 else "SIDE")
            else:
                zones.append("WALL_GRID")
        tags.append(zones)
    A=assemble(patches,tags,links,1.e-10*h)
    need(len(openings)==6,"Expected six model apertures")
    return A,openings

def planes(A):
    """Construct exact planar TIN patches for this rectilinear test only."""
    lines=["// tetin file version 1.1","// Rotated rectangular grid sample in mm","set_triangulation_tolerance 0.001"]
    for j,tag in enumerate(["FLUID"]+A.names):
        lines.append(f"define_family {tag} color {1254130+1215400*j}")
    for b,(chart,tags) in enumerate(zip(A.grids,A.zones)):
        for f,tag in enumerate(tags):
            if tag is None:
                continue
            p=side(chart,f)
            pts=A.xyz[p[::p.shape[0]-1,::p.shape[1]-1].ravel()]
            lines.extend([f"define_surface name S{b}_{f} family {tag} tetra_size 1e+10",
                          "bspline","2,2,2,2,0","0,0,1,1","0,0,1,1"])
            lines.extend(",".join(f"{v:.17g}" for v in pt) for pt in pts)
    return "\n".join(lines+["affix 0","define_model 1e+10 reference_size 1 units mm","return",""])

def verify_openings(A,openings):
    reports=[]
    for b in openings:
        entry=section_for_block(A,b,4)
        exit_faces=section_for_block(A,b,5)
        r=trace(A,entry,exit_faces,7)
        need(r["quads"]==100 and r["visited"]==700,"Passage count mismatch")
        reports.append(r)
    need(len(reports)==6,"Check each aperture")
    return reports

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--angle",type=float,default=20.)
    p.add_argument("--export",type=Path,help="Optional fresh project directory")
    args=p.parse_args()
    A,holes=grid_fin(args.angle)
    report=audit(A.xyz,A.hex,A.walls(["WALL_GRID"]),height=.25,rel=1.e-9)
    need(report["geometry_pass"],str(report))
    paths=verify_openings(A,holes)
    print("Blocks",len(A.grids),"cells",len(A.hex),"nodes",len(A.xyz),"wall",report["wall_height"])
    print("Apertures",len(paths),"through-lines",sum(z["quads"]for z in paths))
    if args.export:
        from export_pilot import export
        from verify_pilot import fluent,premesh
        types={"WALL_GRID":"wall","SIDE":"symmetry","PORT_A":"pressure-inlet","PORT_B":"pressure-outlet"}
        export(A,planes(A),args.export,types)
        print(fluent(A,args.export/"grid.msh",types))
        print(premesh(A,args.export/"grid.bmesh"))

