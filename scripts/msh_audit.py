#!/usr/bin/env python3
"""Rebuild conformal HEX8 directly from the classic binary64 files written by this skill.
One 3-D node section, one HEX8 fluid section and pure quad zones. All coordinates stay in metres.
This is deliberately a narrow reader. It refuses mixed, compressed, HDF5 and unsupported layouts.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import numpy as np
from hexcheck import FACES, audit
from topology import check, njit
from export_pilot import CODES

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

@dataclass(frozen=True)
class Zone:
    ident: int
    start: int
    count: int
    offset: int
    kind: str
    name: str

@dataclass(frozen=True)
class Header:
    path: Path
    nodes: int
    cells: int
    faces: int
    xyz: int
    zones: tuple[Zone, ...]
    stamp: tuple[int, int]

def file_stamp(path):
    stat=path.stat()
    return stat.st_size,stat.st_mtime_ns

def read_header(path):
    path=Path(path).resolve(strict=True)
    stamp=file_stamp(path)
    with path.open("rb") as stream:
        def line():
            while True:
                data=stream.readline(32768)
                need(data.endswith(b"\n"),f"Truncated or unsupported line at {stream.tell()}")
                data=data.strip()
                if data and not (data.startswith(b'(0 "') and data.endswith(b'")')):
                    return data
        def header(k,binary=False):
            fields=line()
            prefix=f"({k} (".encode()
            suffix=b")" if binary else b"))"
            need(fields.startswith(prefix) and fields.endswith(suffix),f"Expected section {k}")
            row=fields[len(prefix):-len(suffix)].split()
            need(len(row)==5 and all(re.fullmatch(rb"[0-9a-fA-F]{1,8}",x) for x in row),
                 f"Unexpected header {k}")
            return [int(x,16) for x in row]
        def count(k,dim):
            z,first,last,kind,d=header(k)
            need((z,first,kind,d)==(0,1,0,dim) and 0<last<2**31,f"Invalid count for section {k}")
            return last
        def end(k):
            need(b" ".join(line().split())==f"End of Binary Section {k})".encode(),f"Bad end of {k}")
        def block(k,size):
            need(stream.read(1)==b"(",f"Missing binary payload in {k}")
            offset=stream.tell()
            need(offset+size<stamp[0],"Truncated binary array")
            stream.seek(size,1)
            need(line()==b")",f"Noncanonical binary payload for {k}")
            end(k)
            return offset
        need(line()==b"(4 (60 0 0 1 2 4 4 4 8 4 8))" and line()==b"(2 3)","Expected 3D little-endian layout")
        n=count(10,3)
        node,*head=header(3010,True)
        need(node>0 and head==[1,n,1,3],"Expected one binary64 node zone")
        xyz=block(3010,24*n)
        m=count(12,0)
        volume,*head=header(3012,True)
        need(volume>0 and node!=volume and head==[1,m,1,4],"Expected one pure HEX8 zone")
        end(3012)
        nf=count(13,0)
        zones={}
        first=1
        while first<=nf:
            z,a,b,code,width=header(3013,True)
            need(z>0 and z not in zones and z not in (node,volume),"Duplicate zone ID")
            need(a==first and first<=b<=nf and width==4,"Expected consecutive pure quad zones")
            offset=block(3013,24*(b-a+1))
            zones[z]=(a,b-a+1,offset,code)
            first=b+1
        declared={}
        for _ in range(len(zones)+1):
            mat=re.fullmatch(rb"\(39 \((\d+) ([\w-]+) ([A-Za-z0-9_.+-]+)\)\(\)\)",line())
            need(mat is not None,"Unexpected zone name declaration")
            z=int(mat[1])
            need(z not in declared,"Duplicate zone declaration")
            declared[z]=mat[2].decode(),mat[3].decode()
        need(not stream.read(4096).strip() and stream.tell()==stamp[0],"Unexpected trailing content")
        need(set(declared)==set(zones)|{volume} and declared[volume][0]=="fluid","Missing or incorrect zone")
        need(len(set(v[1] for v in declared.values()))==len(declared),"Nonunique zone name")
        table=[]
        for z,(a,length,offset,code) in zones.items():
            kind,name=declared[z]
            need(({"interior":2,**CODES}).get(kind)==code,"Zone type or number mismatch")
            table.append(Zone(z,a,length,offset,kind,name))
        need(nf+sum(u.count for u in table if u.kind=="interior")==6*m,"Side count mismatch")
        return Header(path,n,m,nf,xyz,tuple(table),stamp)


@njit
def _add(h,rows,start,n,inside):
    # Use the first incident loop as local k-. Recover k+ from the four adjacent edges.
    for r in range(len(rows)):
        row=rows[r]
        if row[4]<=0 or row[4]>len(h) or row[5]<0 or row[5]>len(h) or row[4]==row[5] or (row[5]>0)!=inside:
            return start+r
        for k in range(4):
            if row[k]<=0 or row[k]>n:
                return start+r
            for l in range(k):
                if row[k]==row[l]:
                    return start+r
        for side in range(1+int(inside)):
            cell=row[4+side]-1
            if h[cell,0]<0:
                for k in range(4):
                    h[cell,k]=row[(k*(1-2*side))&3]-1
                continue
            mask=0
            for k in range(4):
                v=row[k]-1
                if v==h[cell,0] or v==h[cell,1] or v==h[cell,2] or v==h[cell,3]:
                    mask|=1<<k
            if mask==0:
                continue
            if mask!=3 and mask!=6 and mask!=9 and mask!=12:
                return start+r
            for k in range(4):
                if mask&(1<<k):
                    v=row[k]-1
                    pos=0
                    while pos<4 and v!=h[cell,pos]:
                        pos+=1
                    if pos>=4:
                        return start+r
                    t=(k-1)&3
                    if mask&(1<<t):
                        t=(k+1)&3
                    top=row[t]-1
                    if h[cell,pos+4]>=0 and h[cell,pos+4]!=top:
                        return start+r
                    h[cell,pos+4]=top
    return 0

@njit
def _identify(h,cell,q,sign):
    a=q[0]-1
    for f in range(6):
        for i in range(4):
            if h[cell,FACES[f,i]]==a:
                if (h[cell,FACES[f,(i+sign)&3]]==q[1]-1 and
                    h[cell,FACES[f,(i+2)&3]]==q[2]-1 and
                    h[cell,FACES[f,(i-sign)&3]]==q[3]-1):
                    return f
                break
    return -1

@njit
def _consume(h,nei,rows,start,zone,which,wall_pos):
    # One visit to each owner side. -1 means unused, negative zone tags start from -2.
    for r in range(len(rows)):
        q=rows[r]
        i=q[4]-1
        j=q[5]-1
        if i<0 or i>=len(h) or j< -1 or j>=len(h):
            return start+r
        f=_identify(h,i,q,1)
        if f<0 or nei[i,f]!=-1:
            return start+r
        if j>=0:
            g=_identify(h,j,q,-1)
            if g<0 or nei[j,g]!=-1:
                return start+r
            nei[j,g]=i
            nei[i,f]=j
        else:
            nei[i,f]=-zone-1
            if wall_pos>=0:
                if wall_pos+r>=len(which):
                    return start+r
                which[wall_pos+r,0]=i
                which[wall_pos+r,1]=f
    return 0

@njit
def _complete(h):
    for i in range(len(h)):
        for j in range(8):
            if h[i,j]<0:
                return i
            for k in range(j):
                if h[i,j]==h[i,k]:
                    return i
    return -1

def iter_quads(info,chunk=262144):
    need(file_stamp(info.path)==info.stamp,"Input changed after header scan")
    with info.path.open("rb") as f:
        for z in info.zones:
            f.seek(z.offset)
            for i in range(0,z.count,chunk):
                m=min(chunk,z.count-i)
                data=np.fromfile(f,dtype="<i4",count=m*6)
                need(data.size==m*6,"Truncated face array")
                yield z,i,data.reshape(m,6)

def estimate(h,wall_names,topo):
    total=56*h.cells+8*sum(z.count for z in h.zones if z.name in wall_names)
    if topo:
        total+=4*(h.nodes+1+14*h.cells)
    return total

@contextmanager
def rebuild(info,scratch,wall_names=(),topo=False,reserve=0,progress=None):
    """Yield temporary x,h,neighbors,wall owners. Consume inside with, copy any data needed later."""
    names=set(wall_names)
    ok={z.name for z in info.zones if z.kind=="wall"}
    need(not names-ok,f"Unknown or non-wall zones {sorted(names-ok)}")
    need(info.nodes>=8 and all(z.ident<2**31-1 for z in info.zones),"Unsupported ID size")
    if topo:
        need(8*info.cells<2**31,"Topology audit needs wider indices for this case")
    scratch=Path(scratch).resolve(strict=True)
    need(scratch.is_dir() and np.isfinite(reserve) and reserve>=0,"Invalid scratch directory or reserve")
    required=estimate(info,names,topo)+reserve
    need(shutil.disk_usage(scratch).free>=required,f"Need {required/2**30:.3f} GiB free including reserve")
    active=[]
    with TemporaryDirectory(dir=scratch,prefix="hex-read-") as d:
        try:
            def track(a):
                active.append(a)
                return a
            def work(name,shape):
                a=track(np.memmap(Path(d)/name,mode="w+",shape=shape,dtype=np.int32))
                a.fill(-1)
                return a
            x=track(np.memmap(info.path,dtype="<f8",mode="r",offset=info.xyz,shape=(info.nodes,3)))
            h=work("cells",(info.cells,8))
            for z,i,q in iter_quads(info):
                bad=_add(h,q,z.start+i,info.nodes,z.kind=="interior")
                need(bad==0,f"Broken HEX8 or invalid owner at face {bad}, zone {z.name}")
            where=_complete(h)
            need(where<0,f"Cell {where+1} does not have eight distinct corners")
            if progress:
                progress("Rebuilt HEX8 corner indices")
            nei=work("neighbors",(info.cells,6))
            nwall=sum(z.count for z in info.zones if z.name in names)
            wall=work("walls",(nwall,2)) if nwall else np.empty((0,2),dtype="i4")
            pos=0
            for z,i,q in iter_quads(info):
                use=z.name in names
                bad=_consume(h,nei,q,z.start+i,z.ident,wall,pos if use else -1)
                need(bad==0,f"Wrong face loop, reversed interface or duplicate owner at face {bad}, zone {z.name}")
                if use:
                    pos+=len(q)
            need(pos==nwall,"Incomplete wall table")
            for i in range(0,info.cells,250000):
                need(not (nei[i:i+250000]==-1).any(),f"Missing cell side near cell {i+1}")
            need(file_stamp(info.path)==info.stamp,"Mesh changed while checking connectivity")
            if progress:
                progress("Consumed six oriented sides per cell")
            yield x,h,nei,wall if nwall else None
            need(file_stamp(info.path)==info.stamp,"Mesh changed during readback")
        finally:
            for a in reversed(active):
                a._mmap.close()


def inspect(info,scratch,wall_names=(),height=None,min_d=.0,rel=.01,topo=True,reserve=0,progress=None,chunk=16000):
    need(height is None or wall_names,"Use --walls to select physical wall zones for --height")
    with rebuild(info,scratch,wall_names,topo,reserve,progress) as (x,h,nei,wall):
        result={"length_unit":"m","faces":info.faces,
                "face_zones":{z.name:{"type":z.kind,"faces":z.count} for z in info.zones}}
        if topo:
            result["topology"]=check(h,info.nodes,expected_neighbors=nei,scratch=scratch)
            if progress:
                progress("Checked connectivity, components and vertex links")
        result["geometry"]=audit(x,h,wall,height=height,min_d=min_d,rel=rel,chunk=chunk)
        result["height_zones"]=sorted(wall_names)
        return result

def main():
    import sys
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--scratch",type=Path)
    p.add_argument("--reserve-gib",type=float,default=1.)
    p.add_argument("--list",action="store_true",help="List zones and required scratch bytes without scanning cell data")
    p.add_argument("--walls",nargs="+",default=[],help="Exact physical wall names, excluding computational caps")
    p.add_argument("--height",type=float,help="Target height in metres")
    p.add_argument("--rel",type=float,default=.01)
    p.add_argument("--min-d",type=float,default=.0)
    p.add_argument("--chunk",type=int,default=16000)
    p.add_argument("--skip-topology",action="store_true",help="Skip independent face pairing and manifold audit")
    a=p.parse_args()
    info=read_header(a.file)
    topo=not a.skip_topology
    if a.list:
        print(json.dumps({"nodes":info.nodes,"cells":info.cells,"faces":info.faces,
                          "work_bytes":estimate(info,a.walls,topo),
                          "zones":[vars(z) for z in info.zones]},indent=2))
        return
    if not a.scratch:
        p.error("Please supply --scratch with an existing work directory.")
    report=inspect(info,a.scratch,a.walls,a.height,a.min_d,a.rel,topo,a.reserve_gib*2**30,
                   lambda s:print(s,file=sys.stderr,flush=True),a.chunk)
    print(json.dumps(report,indent=2,allow_nan=False))
    if not report["geometry"]["geometry_pass"]:
        raise SystemExit(1)

if __name__=="__main__":
    main()

