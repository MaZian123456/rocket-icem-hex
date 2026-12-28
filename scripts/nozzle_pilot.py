"""Local open engine cutout. Shared axial port, inner and outer walls, and a recessed computational cut.
Dimensions in mm. A cylindrical test of topology around a sharp lip, not a nozzle performance model.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from duct_pilot import sector
from mapped import assemble, layers, need
from passages import trace, section_for_block
from hexcheck import audit
from topology import check

WALLS=("WALL_INNER","WALL_LIP","WALL_OUTER")
TYPES={**{s:"wall" for s in WALLS},"DEEP_CUT":"pressure-inlet",
       "OPEN_END":"pressure-outlet","SIDE":"symmetry","OUTER_END":"pressure-outlet"}

def nozzle(n=12,inner_layers=16,outer_layers=20,lip=8,front=18,recess=26,h=.25):
    """At x=0 only the annular strip is solid. Ring sectors share their entire interface grids."""
    ri,ro,far,half=12.,14.,26.,4.6
    t=np.linspace(-np.pi/4,np.pi/4,n+1)
    dr=h/np.cos(np.pi/(4*n))
    x0=-layers(16.,h,front,1.25)[::-1]
    x1=layers(32.,h,recess,1.25)
    y,z=np.meshgrid(half*np.tan(t),half*np.tan(t))
    ring0=np.column_stack([ri-layers(ri-half/np.cos(theta),dr,inner_layers,1.25)[::-1] for theta in t])
    ring1=np.broadcast_to(np.linspace(ri,ro,lip+1)[:,None],(lip+1,n+1))
    ring2=np.broadcast_to((ro+layers(far-ro,dr,outer_layers,1.25))[:,None],(outer_layers+1,n+1))
    patches,tags,links,ids=[],[],[],{}
    def add(key,x,y,z,walls):
        grid=np.empty((len(x),*y.shape,3))
        grid[...,0]=x[:,None,None]
        grid[...,1]=y
        grid[...,2]=z
        ids[key]=len(patches)
        patches.append(grid)
        tags.append(walls)
    for k,x in enumerate((x0,x1)):
        ends=["OPEN_END",None] if k==0 else [None,"DEEP_CUT"]
        add((k,-1,0),x,y,z,[None]*4+ends)
        for j,r in enumerate((ring0,ring1,ring2)):
            if k and j==1:
                continue
            surfaces=[None,None,None,None]+ends
            if j==2:
                surfaces[3]="SIDE"
                if k:
                    surfaces[2]="WALL_OUTER"
                    surfaces[5]="OUTER_END"
            if j==0 and k:
                surfaces[3]="WALL_INNER"
            if j==1:
                surfaces[5]="WALL_LIP"
            for b in range(4):
                add((k,j,b),x,*sector(r*np.sin(t),r*np.cos(t),b),surfaces.copy())
    for (k,j,b),idx in ids.items():
        if j>=0:
            links.append((idx,1,ids[k,j,(b+1)%4],0))
            if j==0:
                links.append((ids[k,-1,0],(3,1,2,0)[b],idx,2))
            elif k==0:
                links.append((ids[k,j-1,b],3,idx,2))
        if k:
            links.append((ids[0,j,b],5,idx,4))
    A=assemble(patches,tags,links,tol=1.e-10)
    bore=[ids[1,-1,0]]+[ids[1,0,b] for b in range(4)]
    def plane(f):
        return np.vstack([section_for_block(A,i,f) for i in bore])
    mouth,cut=plane(4),plane(5)
    need(len(mouth)==n*n+4*n*inner_layers,"Unexpected port area count")
    return A,mouth,cut

def check_port(A,mouth,cut,depth):
    need((A.nei[tuple(cut.T)]==-1-A.names.index("DEEP_CUT")).all(),"Missing recessed cut")
    q=trace(A,mouth,cut,depth,open_entry=True,open_exit=False)
    need(q["min_steps"]==q["max_steps"]==depth,"A passage stops prematurely")
    return q


def tin():
    """Exact homogeneous quarter-circles, annuli, and planes for the fixed cutout dimensions."""
    lines=["// tetin file version 1.1","// Open nozzle and outer fluid test in mm","set_triangulation_tolerance 0.001"]
    for j,tag in enumerate(["FLUID",*TYPES]):
        lines.append(f"define_family {tag} color {1033130+1492010*j}")
    c=2.**-.5
    def patch(tag,label,p,q):
        lines.extend([f"define_surface name {label} family {tag} tetra_size 1e+10",
                      "bspline","3,2,3,2,1","0,0,0,1,1,1","0,0,1,1"])
        lines.extend(",".join(f"{v:.17g}" for v in row) for row in [*p,*q])
    def arc(x,r,j):
        return [(x*w,*sector(y*r*c,r*c/w,j),w) for y,w in [(-1.,1.),(0.,c),(1.,1.)]]
    def core(x,j):
        return [(x*w,*sector(y*4.6,4.6*w,j),w) for y,w in [(-1.,1.),(0.,c),(1.,1.)]]
    for j in range(4):
        for r,tag in ((12.,"WALL_INNER"),(14.,"WALL_OUTER")):
            patch(tag,f"{tag}_{j}",arc(0.,r,j),arc(32.,r,j))
        patch("SIDE",f"Side_{j}",arc(-16.,26.,j),arc(32.,26.,j))
        patch("WALL_LIP",f"Lip_{j}",arc(0.,12.,j),arc(0.,14.,j))
        patch("OUTER_END",f"Ext_{j}",arc(32.,14.,j),arc(32.,26.,j))
        for x,r,tag in ((32.,12.,"DEEP_CUT"),(-16.,26.,"OPEN_END")):
            patch(tag,f"{tag}_{j}",core(x,j),arc(x,r,j))
    for x,tag in ((32.,"DEEP_CUT"),(-16.,"OPEN_END")):
        lines.extend([f"define_surface name {tag}_Core family {tag} tetra_size 1e+10",
                      "bspline","2,2,2,2,0","0,0,1,1","0,0,1,1"])
        lines.extend(f"{x},{y},{z}" for z in (-4.6,4.6) for y in (-4.6,4.6))
    return "\n".join(lines+["affix 0","define_model 1e+10 reference_size 1 units mm","return",""])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export",type=Path,help="Optional new test project folder")
    args=ap.parse_args()
    A,mouth,cut=nozzle()
    print("Open paths",check_port(A,mouth,cut,26))
    print("Topology",check(A.hex,len(A.xyz),expected_neighbors=A.nei))
    r=audit(A.xyz,A.hex,A.walls(WALLS),height=.25,rel=1.e-9,min_d=.1)
    need(r["geometry_pass"],str(r))
    print("Blocks",len(A.grids),"geometry",r["minimum"],"height",r["wall_height"])
    if args.export:
        from export_pilot import export
        from verify_pilot import fluent,premesh
        export(A,tin(),args.export,TYPES)
        print(fluent(A,args.export/"grid.msh",TYPES))
        print(premesh(A,args.export/"grid.bmesh"))

if __name__=="__main__":
    main()

