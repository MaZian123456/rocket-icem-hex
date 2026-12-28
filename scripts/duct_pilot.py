"""Regenerate a five-block tapered, open duct, in mm. Pilot only, not a flight geometry."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from mapped import assemble,layers,need
from hexcheck import audit

def sector(y,z,n):
    for _ in range(n):
        y,z=z,-y
    return y,z

def make_duct(length=80.,r0=12.,r1=18.,first=.25,n=10,nr=14,nx=44):
    """Square core plus four annular sectors. Both ports share the same five charts."""
    need(min(length,r0,r1,first)>0 and min(n,nr,nx)>=2,"Choose positive dimensions and at least two intervals")
    theta=np.linspace(-np.pi/4,np.pi/4,n+1)
    x=np.linspace(0.,length,nx+1)
    r=np.linspace(r0,r1,nx+1)
    s=.38*r
    a=s[:,None]*np.tan(theta)
    shape=(len(x),n+1,n+1)
    core=np.empty((*shape,3))
    core[...,0]=x[:,None,None]
    core[...,1]=a[:,None,:]
    core[...,2]=a[:,:,None]
    patches=[core]
    end=['PORT_A','PORT_B']
    tags=[[None]*4+end]
    links=[]
    # Account for the chord and the inclination of the wall when setting the normal height.
    c=np.cos((theta[1]-theta[0])*.5)
    dr=first*np.hypot(1.,c*(r1-r0)/length)/c
    rays=np.empty((nx+1,nr+1,n+1))
    for k in range(nx+1):
        for i,t in enumerate(theta):
            gap=r[k]-s[k]/np.cos(t)
            rays[k,:,i]=r[k]-layers(gap,dr,nr)[::-1]
    y,z=rays*np.sin(theta),rays*np.cos(theta)
    for j,central in enumerate((3,1,2,0)):
        q=np.empty((*rays.shape,3))
        q[...,0]=x[:,None,None]
        q[...,1],q[...,2]=sector(y,z,j)
        patches.append(q)
        tags.append([None,None,None,"WALL_DUCT"]+end)
        links.append((0,central,j+1,2))
        links.append((j+1,1,(j+1)%4+1,0))
    return assemble(patches,tags,links,tol=1.e-11*max(length,r0,r1))

def analytic_tin(length=80.,r0=12.,r1=18.):
    """ICEM pilot geometry. Four exact rational quarter-frusta, two planar ends split into five patches each."""
    lines=["// tetin file version 1.1","// Open duct pilot in mm","set_triangulation_tolerance 0.001",
           "define_family FLUID color 12109107","define_family PORT_A color 3375598",
           "define_family PORT_B color 3316191","define_family WALL_DUCT color 5790776"]
    def surf(name,tag,ctrl):
        lines.append(f"define_surface name {name} family {tag} tetra_size 1e+10")
        lines.append("bspline")
        nu=len(ctrl[0])
        lines.extend([f"{nu},2,{nu},2,1","0,0,1,1" if nu==2 else "0,0,0,1,1,1","0,0,1,1"])
        for row in ctrl:
            for p in row:
                lines.append(",".join(f"{u:.16g}" for u in p))
    c=2.**-.5
    def arc(x,r,j):
        # Homogeneous quadratic quarter circle. The middle control pole is at r/c before weighting.
        return [(x*w,*sector(y*r*c,r*c/w,j),w)for y,w in [(-1.,1.),(0.,c),(1.,1.)]]
    def flat(x,s,j):
        return [(x*w,*sector(y*s,s*w,j),w)for y,w in [(-1.,1.),(0.,c),(1.,1.)]]
    for j in range(4):
        surf(f"Sector_{j}","WALL_DUCT",[arc(0.,r0,j),arc(length,r1,j)])
    for x,r,tag in [(0.,r0,"PORT_A"),(length,r1,"PORT_B")]:
        s=.38*r
        surf(tag+"_Core",tag,[[(x,y,z,1.) for y in (-s,s)]for z in (-s,s)])
        for j in range(4):
            surf(f"{tag}_{j}",tag,[flat(x,s,j),arc(x,r,j)])
    return "\n".join(lines+["affix 0","define_model 1e+10 reference_size 1 units mm","return",""])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path,help="New test directory")
    ap.add_argument("--export",action="store_true",help="Also write ICEM 22.1 pilot and classic binary Fluent mesh")
    a=ap.parse_args()
    mesh=make_duct()
    wall=mesh.walls(["WALL_DUCT"])
    report=audit(mesh.xyz,mesh.hex,wall,height=.25,rel=1.e-7)
    need(report["geometry_pass"],str(report))
    a.output.mkdir(parents=True,exist_ok=False)
    for name,x in [("points",mesh.xyz),("cells",mesh.hex),("walls",wall)]:
        np.save(a.output/(name+".npy"),x,allow_pickle=False)
    if a.export:
        from export_pilot import export
        export(mesh,analytic_tin(),a.output/"project",{"WALL_DUCT":"wall","PORT_A":"pressure-inlet","PORT_B":"pressure-outlet"})
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()

