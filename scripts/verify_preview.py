#!/usr/bin/env python3
"""Read back an offline preview. Compare every surface vertex and quad with the specified MSH."""
from __future__ import annotations
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from msh_audit import read_header, file_stamp, need, njit
from mesh_planes import coords, quad, basis, mesh_kind, STRIDE, extract
from wire_codec import segment_data

@njit
def _unpack(source,pos,n,w):
    a=np.empty((n,w),np.int32)
    for i in range(n):
        for k in range(w):
            shift=0
            u=0
            while True:
                if pos>=len(source) or shift>28: raise ValueError('Bad LEB128 data')
                c=int(source[pos])
                pos+=1
                u|=(c&127)<<shift
                if c<128: break
                shift+=7
            if u>4294967295: raise ValueError('Value above uint32')
            v=((u>>1)^(-(u&1)))+(int(a[i-1,k]) if i else 0)
            a[i,k]=(v+2147483648)%4294967296-2147483648
    return a,pos

class Payload:
    def __init__(self,txt):
        self.data=np.frombuffer(gzip.decompress(base64.b64decode(txt,validate=True)),np.uint8)
        self.pos=0
    def read(self,n,w):
        need(0<n*w<=len(self.data)-self.pos,'Truncated payload')
        a,self.pos=_unpack(self.data,self.pos,int(n),int(w))
        return a
    def done(self):
        need(self.pos==len(self.data),'Trailing data')

def verify(msh,html,angle=None,recompute=False):
    h=msh if hasattr(msh,"face_array") else read_header(msh)
    html=Path(html); stamp=file_stamp(html)
    with html.open('rb') as f:
        prefix=f.read(min(1<<20,stamp[0]))
    cfg=re.search(rb'<script type="application/json" id="config">([^\n]+?)</script>',prefix)
    need(cfg is not None,'No preview metadata')
    m=json.loads(cfg[1])
    for k,v in [('name',h.path.name),('cells',h.cells),('nodes',h.nodes),('faces',h.faces)]:
        need(m[k]==v,'Incorrect preview '+k)
    if angle is not None: need(m['angle']==angle,'Unexpected angle')
    src=m['source']
    need(src['points']==h.nodes and src['start']==h.xyz and src['bytes']==h.stamp[0],'Wrong source layout')
    need(src['stride']==STRIDE and src['nb']==(h.nodes+STRIDE-1)//STRIDE and
         src['fb']==sum((z.count+STRIDE-1)//STRIDE for z in h.zones),'Wrong index length')
    need(src['zones']==[[z.offset,z.count,mesh_kind(z)] for z in h.zones],'Zone layout mismatch')
    if hasattr(h,"fingerprint"):
        need(m.get("embeddedOnly") and m.get("sourceFormat")==h.path.suffix[1:].upper(),"Wrong preview source")
        for key,value in h.fingerprint().items():
            need(value==src.get(key),"Different input "+key)
    else:
        d=hashlib.sha256()
        with h.path.open('rb') as f:
            need(len(src['sample'])>=2,'Missing mismatch guard')
            for a in src['sample']:
                need(0<=a<=h.stamp[0]-512,'Bad sample offset')
                f.seek(a)
                d.update(f.read(512))
        need(d.hexdigest()==src['digest'],'Wrong MSH samples')
    xyz=coords(h)
    surfaces={s['key']:s for s in m['surfaces']}
    zones={'z'+str(z.ident):z for z in h.zones if z.kind!='interior'}
    need(set(surfaces)==set(zones) and len(m['surfaces'])==len(zones),'Missing or duplicate surface')
    cuts={s['key']:s for s in m['cuts']}
    need(len(cuts)>0 and len(cuts)==len(m['cuts']),'Missing or duplicate planes')
    scale=m['scale']
    need(scale>=1,'Unsupported display scale')
    expected_boxes=expected=None
    if recompute:
        planes=[basis(c['axis'],c['at']) for c in cuts.values()]
        expected_boxes,raw=extract(h,planes)
        expected=dict(zip(cuts,raw))
    found=set();nq=lines=0
    with html.open('rb') as f:
        for line in f:
            if not line.startswith(b'<script type="application/octet-stream"'):continue
            tag,blob=line.strip().split(b'>',1)
            key=tag.split(b'id="',1)[1][:-1].decode('ascii')
            need(key not in found and blob.endswith(b'</script>'),'Bad or duplicate preview record')
            found.add(key);p=Payload(blob[:-9])
            if key in zones:
                z=zones[key];s=surfaces[key]
                need(z.name==s['name'] and z.count==s['faces'] and z.kind==s['kind'],'Wrong patch '+key)
                xyz_q=p.read(s['nodes'],3)
                local=p.read(s['faces'],4)
                need(0<=local.min() and local.max()<len(xyz_q),'Surface connectivity out of range')
                fz=quad(h,z)
                ids=np.unique(fz[:,:4])
                need(len(ids)==len(xyz_q) and np.array_equal(ids[local],fz[:,:4]),'Incorrect quad cycles '+z.name)
                pts=xyz[ids-1]*1000.
                need(np.array_equal(np.rint(pts*scale).astype(np.int32),xyz_q),'Incorrect coordinates '+z.name)
                nq+=z.count
            elif key=='groupsIndex':
                for which,n in enumerate((src['nb'],src['fb'])):
                    q=p.read(n,6)
                    need(np.all(q[:,3:]>=q[:,:3]),'Invalid spatial box')
                    if which==1 and expected_boxes is not None:
                        need(np.all(q[:,:3]<=expected_boxes[:,:3]*10) and
                             np.all(q[:,3:]>=expected_boxes[:,3:]*10),'Nonconservative face index')
            elif key in cuts:
                spec=cuts[key];b=basis(spec['axis'],spec['at'])
                need(np.max(np.abs(b-spec['basis']))<1.e-9,'Incorrect plane basis')
                need(any(k==0 and nv>0 and ne>0 for k,nv,ne in spec['layers']),'No interior segments')
                if expected is not None:
                    need(sorted(expected[key])==[u[0] for u in spec['layers']],'Incomplete plane layers')
                for k,nv,ne in spec['layers']:
                    v=p.read(nv,2);e=p.read(ne,2)
                    need(k in (0,1,2,3) and e.min()>=0 and e.max()<nv,'Plane indices out of range')
                    need(np.all(e[:,0]!=e[:,1]),'Degenerate displayed line')
                    for j in range(3):
                        c=v[:,0]*(b[j]/scale)+v[:,1]*(b[j+3]/scale)+b[6+j]*b[9]
                        need(m['box'][j]-2/scale<=c.min() and c.max()<=m['box'][j+3]+2/scale,
                             'Endpoint outside MSH')
                    if expected is not None:
                        seg=segment_data(np.concatenate(expected[key].pop(k)),scale)
                        need(np.array_equal(v[e].reshape(-1,4),seg),'Displayed section differs from MSH '+key)
                    lines+=ne
            else:
                raise ValueError('Unexpected record '+key)
            p.done()
    need(found==set(surfaces)|set(cuts)|{'groupsIndex'},'Missing data')
    need(file_stamp(h.path)==h.stamp and file_stamp(html)==stamp,'Input changed while verifying')
    return dict(source=m['name'],angle=m['angle'],quads=nq,planes=len(cuts),segments=lines,
                sections_recomputed=recompute,bytes=stamp[0])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('msh',type=Path)
    parser.add_argument('html',type=Path)
    parser.add_argument('--angle',type=float)
    parser.add_argument('--recompute',action='store_true',help='Also compare every embedded plane to new cuts from the source')
    args=parser.parse_args()
    print(json.dumps(verify(args.msh,args.html,args.angle,args.recompute),ensure_ascii=False))

if __name__=='__main__': main()
