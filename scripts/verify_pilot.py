"""Independent byte and face checks for export_pilot's restricted binary layout. Not a general Fluent parser."""
from __future__ import annotations
from pathlib import Path
import struct
import re
import numpy as np
from mapped import need
from hexcheck import FACES
from export_pilot import ordered_entities, CODES

def fluent(A,path,types,chunk=65000):
    """Check every coordinate, zone, owner-side cycle and neighbor-side cycle. One byte of marks per hex."""
    n,m = len(A.xyz),len(A.hex)
    mask=np.zeros(m,np.uint8)
    face_index=np.full((8,8,8,8),-1,np.int32)
    for f,row in enumerate(FACES):
        for r in range(4):
            face_index[tuple(np.roll(row,r))]=f
    def take(q,c,other):
        need(np.all((0<=c)&(c<m)),"Invalid owner")
        verts=A.hex[c]
        loc=[]
        for v in q.T:
            matched=verts==v[:,None]
            need((matched.sum(1)==1).all(),"Face corner is not a unique node of its cell")
            loc.append(matched.argmax(1))
        face=face_index[tuple(loc)]
        need((face>=0).all(),"Face is not an inward, cyclically ordered HEX8 side")
        need((A.nei[c,face]==other).all(),"Incorrect neighboring cell or boundary")
        np.bitwise_or.at(mask,c,(1<<face).astype(np.uint8))
    totals={}
    kinds={}
    names={}
    faces=[]
    nodes=cells=0
    with Path(path).open("rb")as src:
        for_header=re.compile(rb"\((\d+) \(([0-9a-f ]+)\)\)?\s*")
        while True:
            s=src.readline(4096)
            if not s:
                break
            need(len(s)<4096,"Unexpected record length")
            if s.startswith(b"(39 "):
                v=re.fullmatch(rb"\(39 \((\d+) ([a-z-]+) ([A-Za-z0-9_]+)\)\(\)\)\s*",s)
                need(v,"Bad zone declaration")
                i=int(v[1])
                need(i not in names,"Duplicate zone id")
                names[i]=(v[2].decode(),v[3].decode())
                continue
            if s.startswith(b"(0 ") or s==b"(2 3)\n" or s==b"(4 (60 0 0 1 2 4 4 4 8 4 8))\n":
                continue
            v=for_header.fullmatch(s)
            need(v,"Unexpected layout")
            kind=int(v[1])
            zone,a,b,code,t=(int(w,16)for w in v[2].split())
            if kind in (10,12,13):
                need(zone==0 and a==1 and kind not in totals,"Bad summary")
                totals[kind]=b
                continue
            need(kind in (3010,3012,3013) and zone>0 and b>=a,"Bad binary record")
            if kind==3012:
                need((a,b,code,t)==(1,m,1,4) and cells==0,"Expected one HEX8 region")
                cells=m
                kinds[zone]=("fluid","FLUID")
            else:
                need(src.read(1)==b"(","Invalid binary start")
                pos=src.tell()
                if kind==3010:
                    need((a,b,code,t)==(1,n,1,3) and nodes==0,"Incorrect coordinate block")
                    nodes=n
                    raw=np.memmap(path,dtype="<f8",mode="r",offset=pos,shape=(n,3))
                    for j in range(0,n,chunk):
                        need(np.array_equal(raw[j:j+chunk],A.xyz[j:j+chunk]/1000.),"Coordinate or unit mismatch")
                    src.seek(pos+n*24)
                    need(src.read(1)==b"\n","Bad point terminator")
                else:
                    need(t==4 and a==(faces[-1][1]+1 if faces else 1),"Expected continuous quadrilateral face ranges")
                    faces.append((a,b,zone,code,pos))
                    src.seek(pos+(b-a+1)*24)
                need(src.readline()==b")\n","Bad binary end")
            need(src.readline().split()==[b"End",b"of",b"Binary",b"Section",str(kind).encode()+b")"],"Bad trailer")
    nb=int((A.nei<0).sum())
    need(nodes==n and cells==m and totals=={10:n,12:m,13:(6*m+nb)//2},"Header counts differ")
    need(faces and faces[-1][1]==totals[13],"Incomplete face table")
    required=set(A.names)
    sides=0
    for a,b,zone,code,pos in faces:
        need(zone in names and zone not in kinds,"Missing or duplicate boundary id")
        kind,name=names[zone]
        kinds[zone]=kind,name
        if code==2:
            need((kind,name)==("interior","int_FLUID"),"Missing interior zone")
        else:
            need(name in required and types.get(name)==kind and CODES.get(kind)==code,"Unexpected physical zone")
            required.remove(name)
            bc=-1-A.names.index(name)
        raw=np.memmap(path,dtype="<i4",mode="r",offset=pos,shape=(b-a+1,6))
        for i in range(0,len(raw),chunk):
            part=raw[i:i+chunk]
            need(np.min(part[:,:5])>=1,"Nonpositive face node or first owner")
            q=part[:,:4]-1
            c,d=part[:,4]-1,part[:,5]-1
            if code==2:
                need((c!=d).all(),"Cell is adjacent to itself")
                take(q,c,d)
                take(q[:,::-1],d,c)
                sides+=2*len(q)
            else:
                need((d==-1).all(),"Boundary has a second owner")
                take(q,c,bc)
                sides+=len(q)
    need(not required and names==kinds and len(set(names.values()))==len(names),"Missing, duplicate or extra zone")
    need(sides==6*m and (mask==63).all(),"Missing or reused HEX8 side")
    return {"nodes":n,"hex":m,"faces":totals[13],"consumed_sides":sides}

def premesh(A,path,chunk=100000):
    """Read an original or ICEM re-saved double-precision pre-mesh, including all point index maps."""
    order,entities,boundary=ordered_entities(A)
    n=len(order)
    dt=np.dtype([("ordinal",">i4"),("xyz",">f8",(3,))])
    pos=40+28*n
    with Path(path).open("rb") as src:
        v=struct.unpack(">9I",src.read(36))
        need(v[:1]==(3,) and v[2:]==(2,0,10,pos,n,0,pos),"Unexpected native format or point count")
        x=np.memmap(path,dtype=dt,mode="r",offset=36,shape=n)
        for start in range(0,n,chunk):
            r=order[start:start+chunk]
            need(np.array_equal(x[start:start+chunk]["ordinal"],np.arange(start,start+len(r))),"Point ids changed")
            need(np.array_equal(x[start:start+chunk]["xyz"],A.xyz[r]),"Native coordinates changed")
        src.seek(pos-4)
        need(struct.unpack(">I",src.read(4))[0]==n,"Bad node tail")
        for j,name in enumerate(["prescribed nodes","curve nodes","surface nodes","volume nodes",
                                 "corner_mesh","edge_mesh","face_mesh","block_mesh","sblock_mesh","ublock_mesh"]):
            header=struct.unpack(">15i",src.read(60))
            need(header[0]==len(name) and src.read(len(name)).decode("ascii")==name,"Wrong entity section")
            flag,num,last=header[12:15]
            need(flag in (0,1) and num>=0,"Invalid pre-mesh section")
            if flag:
                data=np.fromfile(src,">i4",count=num)
                need(data.size==num,"Truncated pre-mesh index")
            if j<4:
                lo,hi=[(0,0),(0,0),(boundary,n),(0,boundary)][j]
                if flag:
                    need(np.array_equal(data,np.arange(lo,hi)),"Unexpected node classification")
                else:
                    need((num==lo and last==hi-1) or (hi==lo and last<num),"Wrong node dimension range")
            else:
                expected=entities[j-4] if j<8 else []
                need(flag and num==sum(map(len,expected)),"Incorrect entity count")
                if expected:
                    w=len(expected[0])
                    need(sorted(map(tuple,data.reshape(-1,w).tolist()))==sorted(expected),"Native edge, face or cell mapping changed")
        need(not src.read(1),"Unexpected native file trailer")
    return {"points":n,"entities":[len(y)for y in entities]}

if __name__=="__main__":
    import argparse
    from duct_pilot import make_duct
    p=argparse.ArgumentParser(description="Verify samples generated by duct_pilot.py --export")
    p.add_argument("project",type=Path)
    p.add_argument("--roundtrip",type=Path,help="Optional ICEM re-saved blocking mesh")
    args=p.parse_args()
    A=make_duct()
    print("Fluent",fluent(A,args.project/"grid.msh",{"PORT_A":"pressure-inlet","PORT_B":"pressure-outlet","WALL_DUCT":"wall"}))
    print("ICEM",premesh(A,args.project/"grid.bmesh"))
    if args.roundtrip:
        print("ICEM after reopening",premesh(A,args.roundtrip))

