"""Reference writer for a small or medium 3D mapped pilot with a single fluid region.
ICEM CFD 22.1 ASCII TIN/BLK, native saved pre-mesh, classic Fluent binary64 HEX8.
Input coordinates must be mm. Always re-open in the target version and compare all cells.
"""
from __future__ import annotations
from pathlib import Path
from itertools import combinations,product
import struct
import time
import numpy as np
from mapped import need,PANELS,CORNERS
from hexcheck import FACES,audit

def integer_row(r):
    return " ".join(str(int(x)) for x in r)

def write_blk(A,file):
    with Path(file).open("x",encoding="ascii",newline="\n") as f:
        put=f.write
        put("# ICEM CFD 22.1 | saved structured grid in mm\nMATERIALS\n{\n}\nSURFACE_PARAMS 0\n{\n}\nFAMILIES\n{\n")
        for name in ["FLUID"]+A.names:
            put(name+" 0\n")
        put("}\nSHARED_WALLS\n{\n}\nPREPOINTS 0 internal_ids\n{\n}\nCOMPOSITE_CURVES 0\n{\n}\n")
        put(f"BOUNDARY_FAMILY 0 0 0 0 0 0\nDIMENSION geometry 3 mesh 3 third 2 buffer {len(A.widths)}\nINTERVALS_VALID\n")
        for j,w in enumerate([*A.widths,1]):
            put(f"GRID {j} 2\n{{\n0 {w+1}\n1 2\n}}\n")
        put("CONSTRAINTS\n{\n")
        for j,w in enumerate(A.widths):
            put(f" + {j}:0 >= {w}\n")
        put("}\nNODES new_numbering\n{\n")
        for j,(x,y,z) in enumerate(A.xyz[A.anchors],1):
            put(f"{x:.17g} {y:.17g} {z:.17g} 3 0 {j} x 0 {{ 0 0 0  }}\n")
        put("}\nSUPERBLOCKS\n{\n")
        for j,(r,d,v) in enumerate(zip(A.corners+1,A.dm,A.iv),1):
            header=" ".join(f"{m}:0:{i}" for m,i in zip(d,v))
            put(f"{{ {j} 2 2 2 1 {header} {{ {integer_row(r)} }} {j} 1 0 }}\n")
        put("}\nSUPERFACES\n{\n")
        for r,names in zip(A.corners+1,A.zones):
            for face,name in enumerate(names):
                if name is not None:
                    put(f"{{ 2 2 {2+A.names.index(name)} {integer_row(r[PANELS[face]])} }}\n")
        put("}\nEDGE_CURVES no_interpolate node_nums\n{\n}\nDEFAULT_BUNCHING_LAW default 2\nEDGE_RATIOS node_nums\n{\n}\nreturn\n")

def ordered_entities(A):
    """Split each index product into corners, open edges, open faces and open interiors."""
    n=len(A.xyz)
    ids={int(p):i for i,p in enumerate(A.anchors,1)}
    points=np.empty(n,dtype=np.int32)
    points[:len(ids)]=A.anchors
    offset=len(ids)
    records=[[(j+1,j)for j in range(len(ids))],[],[],[]]
    seen={}
    surface=[]
    def append(dim,hit,data,shape):
        nonlocal offset
        q=data.ravel(order="F")
        if hit in seen:
            pos=seen[hit]
            need(np.array_equal(points[pos:pos+len(q)],q),"Inconsistent shared edge or face order")
            return
        need(offset+len(q)<=n,"More entity points than nodes")
        seen[hit]=offset
        points[offset:offset+len(q)]=q
        records[dim].append((*hit,offset,*shape))
        offset+=len(q)
    for chart,dirs,inv,zones in zip(A.grids,A.dm,A.iv,A.zones):
        # First change from [k,j,i] to [i,j,k], then to increasing global ICEM dimension.
        axes=np.argsort(dirs)
        p=chart.transpose(2,1,0)
        for i in np.flatnonzero(inv):
            p=np.flip(p,axis=i)
        p=p.transpose(axes)
        active=[i for i,a in enumerate(p.shape) if a>2]
        for dim in (1,2,3):
            for mask in combinations(active,dim):
                fixed=[i for i in range(3) if i not in mask]
                for ends in product((0,-1), repeat=len(fixed)):
                    sl=[slice(None)]*3
                    for axis,end in zip(fixed,ends):
                        sl[axis]=end
                    part=p[tuple(sl)]
                    corners=part[tuple(slice(None,None,x-1) for x in part.shape)].ravel(order="F")
                    key=tuple(ids[int(i)] for i in corners)
                    data=part[(slice(1,-1),)*dim]
                    args=(dim,key,data,part.shape if dim<3 else ())
                    if dim==2:
                        original=axes[fixed[0]]
                        face=original*2+((ends[0]!=0)^int(inv[original]))
                        if zones[face] is not None:
                            surface.append(args)
                            continue
                    append(*args)
    boundary_start=offset
    for args in surface:
        append(*args)
    need(offset==n and np.array_equal(np.sort(points),np.arange(n)),"Pre-mesh point map is not bijective")
    return points,records,boundary_start

def write_bmesh(A,file):
    ids,rows,split=ordered_entities(A)
    n=len(ids)
    pos=28*n+40
    need(pos<2**31,"Check this ICEM version's native coordinate block limit")
    with Path(file).open("xb") as f:
        f.write(struct.pack(">9I",3,int(time.time()),2,0,10,pos,n,0,pos))
        for j in range(0,n,200000):
            pick=ids[j:j+200000]
            x=np.empty(len(pick),[("id",">i4"),("xyz",">f8",(3,))])
            x["id"]=np.arange(j,j+len(pick))
            x["xyz"]=A.xyz[pick]
            f.write(x.tobytes())
        f.write(struct.pack(">i",n))
        def record(name,sid,flag,a,b):
            f.write(struct.pack(">15i",len(name),sid,*([0]*10),flag,a,b))
            f.write(name.encode("ascii"))
        record("prescribed nodes",0,0,0,-1)
        record("curve nodes",1,0,0,-1)
        record("surface nodes",2,0,split if split<n else 0,n-1 if split<n else -1)
        record("volume nodes",3,0,0,split-1)
        for name,row in zip(["corner","edge","face","block","sblock","ublock"],rows+[[],[]]):
            r=np.array(row,dtype=">i4")
            record(name+"_mesh",0,1,r.size,0)
            f.write(r.tobytes())
    return ids

# ICEM 22.1 sources a PRJ before opening its TIN and BLK. This local one-shot callback
# runs synchronously after the matching BLK load. It never changes installed Tcl files.
PROJECT=r"""# ICEM CFD 2022 R1 project, mm. Preserve grid.bmesh to retain the saved interior nodes.
array set file_name {
    settings grid.prj
    settings_loaded 1
    tetin grid.tin
    tetin_loaded 1
    blocking grid.blk
    domain {}
    domain_loaded 0
    solver_params {}
    solver_params_loaded 0
    attributes {}
    attributes_loaded 0
    family_boco {}
    family_boco_loaded 0
    cart_file {}
    cart_file_loaded 0
}
array set hex_option {
    hexa_projection_mode 0
    project_to_topo 0
    hexa_update_mode 1
}
set savedTreeVisibility {blockingNode 0 geomPointNode 0 geomCurveNode 0 geomSurfNode 2 block_meshNode 0}
proc ::MappedPilot_read_saved_points {here cmd status result op} {
    trace remove execution ::ic_hex_restore_blocking leave [list ::MappedPilot_read_saved_points $here]
    rename ::MappedPilot_read_saved_points {}
    if {$status != 0 || ![ic_hex_blocking_loaded]} {return}
    if {![string equal -nocase [file normalize [lindex $cmd 1]] [file join $here grid.blk]]} {return}
    set report [ic_hex_read_blocking_mesh [file join $here grid.bmesh]]
    ic_hex_set_out_of_date 0
    ic_hex_set_dim_to_project 2
    mess "$report\n"
}
trace add execution ::ic_hex_restore_blocking leave [list ::MappedPilot_read_saved_points [file dirname [file normalize [info script]]]]
"""

CODES={"wall":3,"pressure-inlet":4,"pressure-outlet":5,"symmetry":7,"pressure-far-field":9,"velocity-inlet":10}
def write_msh(A,file,types):
    """SI binary64; section header numbers in hex, zone-name declarations in decimal."""
    n,m=len(A.xyz),len(A.hex)
    nb=int((A.nei<0).sum())
    nf=(6*m+nb)//2
    need(nb%2==0 and max(n,m,nf)<2**31,"Unbalanced face count or 32-bit overflow")
    need(set(types)==set(A.names) and all(v in CODES for v in types.values()),"Specify supported types for all physical families")
    with Path(file).open("xb") as f:
        def line(s):
            f.write((s+"\n").encode("ascii"))
        line('(0 "Structured HEX8 | coordinates in meters")')
        line("(4 (60 0 0 1 2 4 4 4 8 4 8))")
        line("(2 3)")
        node,volume,inside=[len(A.names)+i for i in (3,4,5)]
        line(f"(10 (0 1 {n:x} 0 3))")
        line(f"(3010 ({node:x} 1 {n:x} 1 3)")
        f.write(b"(")
        for i in range(0,n,200000):
            f.write(np.asarray(A.xyz[i:i+200000]/1000.,dtype="<f8",order="C").tobytes())
        line("\n)")
        line("End of Binary Section 3010)")
        line(f"(12 (0 1 {m:x} 0 0))")
        line(f"(3012 ({volume:x} 1 {m:x} 1 4)")
        line("End of Binary Section 3012)")
        line(f"(13 (0 1 {nf:x} 0 0))")
        start=1
        declarations=[(volume,"fluid","FLUID")]
        for j,name in enumerate(["int_FLUID"]+A.names):
            zone=inside+j
            kind=types[name] if j else "interior"
            code=CODES[kind] if j else 2
            cnt=int((A.nei==-j).sum()) if j else nf-nb
            if cnt==0:
                continue
            declarations.append((zone,kind,name))
            line(f"(3013 ({zone:x} {start:x} {start+cnt-1:x} {code:x} 4)")
            f.write(b"(")
            rows=0
            for a in range(0,m,65000):
                near=A.nei[a:a+65000]
                mask=near==-j if j else near>np.arange(a,a+len(near))[:,None]
                owner,face=np.nonzero(mask)
                nxt=near[owner,face]
                owner+=a
                r=np.empty((len(owner),6),dtype="<i4")
                r[:,:4]=A.hex[owner[:,None],FACES[face]]+1
                r[:,4]=owner+1
                r[:,5]=0 if j else nxt+1
                f.write(r.tobytes())
                rows+=len(r)
            need(rows==cnt,"Incorrect face count")
            start+=rows
            line(")")
            line("End of Binary Section  3013)")
        need(start==nf+1,"Unwritten side")
        for i,kind,name in declarations:
            line(f"(39 ({i} {kind} {name})())")

def export(A,tin,output,types):
    """Use a fresh folder. The supplied ASCII TIN must already contain real geometry and named families."""
    output=Path(output)
    need("define_surface " in tin,"Supply real TIN surfaces")
    families={s.split()[1] for s in tin.splitlines() if s.startswith("define_family ")}
    need(set(A.names+["FLUID"])<=families,"Missing ICEM family")
    report=audit(A.xyz,A.hex)
    need(report["geometry_pass"],str(report))
    output.mkdir(parents=True,exist_ok=False)
    (output/"grid.tin").write_text(tin,encoding="ascii")
    write_blk(A,output/"grid.blk")
    order=write_bmesh(A,output/"grid.bmesh")
    (output/"grid.prj").write_text(PROJECT,encoding="ascii")
    write_msh(A,output/"grid.msh",types)
    return order

