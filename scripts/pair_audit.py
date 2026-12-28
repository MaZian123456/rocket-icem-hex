"""Cross-check this skill's ICEM 22.1 project against its binary64 Fluent MSH without generation caches.
Files are read-only. Checks counts, project references, block anchors, boundary family totals,
and an exact coordinate bijection. This does not prove connectivity or check surface trims.
"""
from __future__ import annotations
from pathlib import Path
import argparse, json, mmap, re, struct
import numpy as np
from msh_audit import read_header, need, njit, file_stamp
from mapped import PANELS

def native(path, count, *, all_fields=False):
    rows={}
    with path.open("rb") as f:
        v=struct.unpack(">9I",f.read(36))
        n=v[6]
        need(v[0]==3 and v[2:5]==(2,0,10) and v[5]==v[8]==28*n+40 and n==count and v[7]==0,
             "Unsupported pre-mesh or different number of nodes")
        f.seek(36+28*n)
        need(f.read(4)==struct.pack(">I",n),"Truncated node buffer")
        for _ in range(10):
            h=struct.unpack(">15i",f.read(60))
            need(0<h[0]<128 and h[12] in (0,1),"Invalid field")
            name=f.read(h[0]).decode("ascii")
            need(name not in rows,"Duplicate field")
            length=h[13] if h[12] else 0
            need(length>=0,"Invalid record length")
            rows[name]=(f.tell(),length)
            f.seek(4*length,1)
        need(f.tell()==path.stat().st_size,"Truncated or unsupported pre-mesh")
    for name,cols in zip(("corner","edge","face","block","sblock","ublock"),(2,4,7,9,0,0)):
        key=name+"_mesh"
        need(key in rows and (rows[key][1]%cols==0 if cols else rows[key][1]==0),
             "Expected structured blocks only, check field "+name)
    return rows if all_fields else rows["corner_mesh"]

@njit
def match_points(points,words,start,x,table,put):
    # Buckets only accelerate indexing. Always compare all three actual components.
    for i in range(len(points)):
        code=0
        for j in range(6):
            u=int(words[i,j]) if points[i,j//2]!=0. else 0
            code=((code^u)*16777619)&4294967295
        k=code%len(table)
        while table[k]!=0:
            idx=abs(int(table[k]))-1
            if points[i,0]==x[idx,0] and points[i,1]==x[idx,1] and points[i,2]==x[idx,2]:
                if put or table[k]<0:
                    raise ValueError("Coincident or reused node in one input")
                table[k]=-table[k]
                break
            k=(k+1)%len(table)
        if table[k]==0:
            if not put:
                raise ValueError("Pre-mesh coordinate absent from MSH. Check pose, file version and units.")
            table[k]=start+i+1

def compare_xyz(solver,bmesh,h,chunk):
    need(np.little_endian,"This reader requires a little-endian host")
    x=np.memmap(solver,dtype="<f8",mode="r",offset=h.xyz,shape=(h.nodes,3))
    try:
        table=np.zeros((h.nodes*3)//2+1,dtype=np.int32)
        for write in [True,False]:
            for i in range(0,h.nodes,chunk):
                s=slice(i,i+chunk)
                if write:
                    p=x[s]
                else:
                    need(np.array_equal(bmesh["id"][s],np.arange(i,min(h.nodes,i+chunk))),
                         "Unexpected native point ids")
                    p=np.ascontiguousarray(bmesh["xyz"][s]/1000.,dtype=np.float64)
                need(np.isfinite(p).all(),"Nonfinite coordinates")
                match_points(p,p.view(np.uint32),i,x,table,write)
        need(table.max()==0,"Unmatched MSH coordinate")
    finally:
        x._mmap.close()

@njit
def panel_lists(panels,n):
    first=np.full(n+1,-1,np.int32)
    link=np.empty(len(panels),np.int32)
    for j in range(len(panels)):
        i=panels[j,3]
        link[j]=first[i]
        first[i]=j
    return first,link

@njit
def count_panels(corners,divs,panels,first,link,seen,totals):
    for i in range(len(corners)):
        for side in range(6):
            f=PANELS[side]
            t=first[corners[i,f[0]]]
            while t>=0:
                if (corners[i,f[1]]==panels[t,4] and corners[i,f[2]]==panels[t,5]
                    and corners[i,f[3]]==panels[t,6]):
                    if seen[t]:
                        raise ValueError("Duplicate panel match")
                    seen[t]=True
                    ax=side//2
                    totals[panels[t,2]-1]+=divs[i,(ax+1)%3]*divs[i,(ax+2)%3]
                    break
                t=link[t]

def block_data(buf,V,C,boundary,chunk):
    def loc(word,off):
        i=buf.find(word,off)
        need(i>=0,"Expected "+word.decode().strip())
        return i
    def batches(start,end):
        while start<end:
            stop=min(start+chunk*100,end)
            if stop<end:
                stop=buf.find(b"\n",stop,end)+1
                if stop==0:
                    stop=end
            yield buf[start:stop]
            start=stop
    a=loc(b"\nFAMILIES\n{\n",0)+len(b"\nFAMILIES\n{\n")
    b=loc(b"}\nSHARED_WALLS",a)
    names=[line.split()[0].decode("ascii") for line in buf[a:b].splitlines()]
    need(names[0]=="FLUID" and len(set(names))==len(names) and set(names[1:])==set(boundary),
         "BLK vs MSH family list")
    start=loc(b"NODES new_numbering\n{\n",b)+len(b"NODES new_numbering\n{\n")
    dims=re.findall(rb"GRID (\d+) 2\n\{\n0 (\d+)\n1 2\n\}",buf[b:start])
    w=np.array([int(width)-1 for i,width in dims],dtype=np.int64)
    need(len(w)>1 and np.min(w)>0 and all(int(pair[0])==i for i,pair in enumerate(dims)),
         "Invalid BLK interval definitions")
    stop=loc(b"}\nSUPERBLOCKS\n{\n",start)
    no=0
    for data in batches(start,stop):
        text=data.replace(b"x",b" ").replace(b"{",b" ").replace(b"}",b" ")
        rows=np.fromstring(text,sep=" ",dtype=float).reshape(-1,10)
        limits=slice(no,no+len(rows))
        ids=np.arange(no+1,no+1+len(rows))
        need(np.array_equal(rows[:,5],ids) and np.array_equal(C[limits,0],ids) and
             np.array_equal(rows[:,:3],V["xyz"][C[limits,1]]),"BLK and pre-mesh corners differ")
        no+=len(rows)
    need(no==len(C),"Corner count mismatch")
    sb=stop+len(b"}\nSUPERBLOCKS\n{\n")
    eb=loc(b"}\nSUPERFACES\n{\n",sb)
    sf=eb+len(b"}\nSUPERFACES\n{\n")
    ef=loc(b"}\nEDGE_CURVES ",sf)
    trans=bytes.maketrans(b"{}:",b"   ")
    panels=np.fromstring(buf[sf:ef].translate(trans),sep=" ",dtype=np.int64).reshape(-1,7)
    need(len(panels)>0 and (panels[:,:2]==2).all() and panels[:,2].min()>=2 and panels[:,2].max()<=len(names)
         and panels[:,3:].min()>=1 and panels[:,3:].max()<=no,"Invalid boundary panel")
    first,link=panel_lists(panels,no)
    seen=np.zeros(len(panels),bool)
    totals=np.zeros(len(names),np.int64)
    nb=nc=0
    for data in batches(sb,eb):
        r=np.fromstring(data.translate(trans),sep=" ",dtype=np.int64).reshape(-1,25)
        ids=np.arange(nb+1,nb+1+len(r))
        ijk=r[:,5:14:3]
        corners=r[:,14:22]
        need(np.array_equal(r[:,0],ids) and np.array_equal(r[:,22],ids) and (r[:,1:5]==[2,2,2,1]).all()
             and (r[:,23:]==[1,0]).all() and (r[:,6:14:3]==0).all() and np.isin(r[:,7:14:3],[0,1]).all()
             and ijk.min()>=0 and ijk.max()<len(w)-1 and corners.min()>=1 and corners.max()<=no,
             "Unexpected superblock format or references")
        divs=w[ijk]
        count_panels(corners,divs,panels,first,link,seen,totals)
        nb+=len(r)
        nc+=int(divs.prod(1).sum())
    need(seen.all(),"Missing or unassigned BLK panel")
    need({s:int(totals[i]) for i,s in enumerate(names) if i}==boundary,"BLK and MSH zone face counts differ")
    return nb,nc,len(panels)

def audit_pair(project,mesh,chunk=100000,progress=None):
    need(chunk>0,"Positive chunk size required")
    root=Path(project)
    files=[root/("grid."+ext) for ext in ("tin","prj","blk","bmesh")]
    tin,prj,blk,bm=files
    orig=[file_stamp(p) for p in files]
    h=read_header(Path(mesh))
    boundary={u.name:u.count for u in h.zones if u.kind!="interior"}
    txt=prj.read_text(encoding="utf-8-sig")
    need(all(s in txt for s in ("tetin grid.tin","blocking grid.blk","ic_hex_read_blocking_mesh","grid.bmesh")),
         "Project references missing")
    # Inspect text only. Never evaluate Tcl here.
    with tin.open("rb") as f:
        names={s.split()[1].decode("ascii") for s in f if s.startswith(b"define_family ")}
    need(set(boundary)|{"FLUID"}<=names,"TIN is missing a boundary family")
    offset,count=native(bm,h.nodes)
    need(0<count<=2*h.nodes,"Invalid corner count")
    v=np.memmap(bm,dtype=[("id",">i4"),("xyz",">f8",3)],mode="r",offset=36,shape=(h.nodes,))
    try:
        corners=np.memmap(bm,dtype=">i4",mode="r",offset=offset,shape=(count//2,2))
        try:
            need(0<=corners[:,1].min()<=corners[:,1].max()<h.nodes,"Invalid native corner reference")
            with blk.open("rb") as fp,mmap.mmap(fp.fileno(),0,access=mmap.ACCESS_READ) as buf:
                nb,nc,nf=block_data(buf,v,corners,boundary,chunk)
            need(nc==h.cells,"BLK interval product count does not match the solver file")
        finally:
            corners._mmap.close()
        if progress:
            progress(f"Verified {nb} block interval products, {nf} panels and {count//2} anchors")
        compare_xyz(h.path,v,h,chunk)
    finally:
        v._mmap.close()
    need(orig==[file_stamp(p) for p in files] and h.stamp==file_stamp(h.path),"File changed during readback")
    return dict(blocks=nb,cells=nc,panels=nf,corners=count//2,boundary_quads=sum(boundary.values()),
                boundary_zones=len(boundary),matched_points=h.nodes,conversion="mm / 1000 to m")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path,help="Folder with grid.prj, grid.tin, grid.blk, grid.bmesh")
    p.add_argument("mesh",type=Path)
    p.add_argument("--chunk",type=int,default=100000)
    a=p.parse_args()
    print(json.dumps(audit_pair(a.project,a.mesh,a.chunk),indent=2))

