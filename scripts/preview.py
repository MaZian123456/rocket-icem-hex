#!/usr/bin/env python3
"""Build one offline interactive viewer from one checked classic binary Fluent HEX8 MSH."""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryFile
import time
import numpy as np
from mesh_planes import (read_header, coords, quad, basis, bounds, node_boxes, mesh_kind,
                         extract, STRIDE, TOL)
from wire_codec import pack, compress, morton, segment_data, surface_data
from msh_audit import file_stamp

ASSETS=Path(__file__).resolve().parent.parent/'assets'/'mesh-preview'
PALETTE=['#9ab8d6','#34c5b2','#f1ac59','#7f9bcd','#86d1ed','#54a6cf','#afacd7','#64c8a1']
ROLES=[
    (r'WALL_BODY','body','箭体','#b6c8dc'),
    (r'WALL_ENGINE','engine','发动机','#70b5df'),
    (r'WALL_FIN_?(\d+)','fin','栅格舵','#37d0bb'),
    (r'WALL_SHAFT_?(\d+)','shaft','舵轴','#f0b45f'),
    (r'WALL_LEGS?','legs','支腿','#6495c7'),
    (r'WALL_ROD_?(\d+)','rod','连杆','#eba05c'),
    (r'WALL_CAVITY','cavity','内腔','#8b9ed2'),
    (r'CAP_?(\d+)','cap','喷管深处截面','#edbd73'),
    (r'FAR.*','far','远场','#95aec2')]

def zone_style(z,i,groups):
    for g in groups:
        if re.fullmatch(g['pattern'],z.name,re.I):
            return g['id'],g['label'],g['color']
    for pat,key,label,color in ROLES:
        if re.fullmatch(pat,z.name,re.I):
            return key,label,color
    if mesh_kind(z)==2: return 'far','外边界','#91afc7'
    return 'zone'+str(z.ident),z.name,PALETTE[i%len(PALETTE)]

def clean(a,places=6):
    return np.around(np.asarray(a,dtype=np.float64),places).tolist()

def default_cuts(extent):
    specs=[]
    for i,axis in enumerate('XYZ'):
        for f in ([.5,.2,.8] if i==0 else [.5]):
            offset=round(extent[i]*(1.-f)+extent[3+i]*f,8)
            specs.append(dict(axis=axis,at=offset,label=axis+' 向截面 '+str(round(100*f))+'%'))
    return specs

def union(a):
    b=np.array([s['box'] for s in a])
    return np.r_[b[:,:3].min(0),b[:,3:].max(0)]

def paired_wires(seg):
    """Index identical quantized endpoints. Each segment is retained as an original face cut."""
    v=np.ascontiguousarray(seg.reshape(-1,2))
    words,inv=np.unique(v.view(np.uint64).ravel(),return_inverse=True)
    p=words.view(np.int32).reshape(-1,2)
    order=morton(np.column_stack([p,p]))
    ids=np.empty(len(order),np.int32)
    ids[order]=np.arange(len(order),dtype=np.int32)
    return p[order],ids[inv].reshape(-1,2)

def encode_index(boxes):
    # Conservative outward rounding in 0.1 mm bins; no possible intersection may be dropped.
    b=boxes*10.
    b[:,:3]=np.floor(b[:,:3])
    b[:,3:]=np.ceil(b[:,3:])
    if np.max(np.abs(b))>=2147483647: raise ValueError('Unsupported model extent for section index')
    return pack(b)

def sample_file(h,samples):
    if hasattr(h, "fingerprint"): return h.fingerprint()
    # This is a mismatch guard, not a full-file checksum or a mesh QA certificate.
    offsets={0,max(0,h.stamp[0]-512)}
    offsets.update(h.xyz+24*int(i) for i in np.linspace(0,h.nodes-1,17))
    offsets.update(h.xyz+24*(i-1) for i in samples)
    offsets=sorted(min(n,h.stamp[0]-512) for n in offsets)
    digest=hashlib.sha256()
    with h.path.open('rb') as f:
        for i in offsets:
            f.seek(i)
            digest.update(f.read(512))
    return {'bytes':h.stamp[0],'points':h.nodes,'start':h.xyz,'stride':STRIDE,
            'eps':TOL,'sample':offsets,'digest':digest.hexdigest(),
            'zones':[[z.offset,z.count,mesh_kind(z)] for z in h.zones]}

def generate(h,plan,stream,log=print):
    t=time.monotonic()
    def say(s):
        log(f'{time.monotonic()-t:6.1f}s  {s}')
    def put(tag,value):
        stream.write((f'<script type="application/octet-stream" id="{tag}">'+value+'</script>\n').encode('ascii'))
    stem=h.path.stem
    match=re.search(r'(?:^|_)PHI([+-]?\d+(?:\.\d+)?)$',stem,re.I)
    angle=(float(match[1]) if match else None)
    m={'model':plan.get('model',stem[:match.start()] if match else stem),
       'angle':plan.get('angle',angle),'name':h.path.name,'nodes':h.nodes,'cells':h.cells,
       'faces':h.faces,'surfaces':[],'cuts':[],'views':plan.get('views',[])}
    if hasattr(h,"face_array"):
        m["sourceFormat"]=h.path.suffix[1:].upper()
        m["info"]=plan.get("info","")
    x=coords(h)
    say(f'{h.path.name} / {h.cells:,} HEX8')
    nb=node_boxes(x)
    if not np.isfinite(nb).all(): raise ValueError('Nonfinite MSH node')
    box=np.r_[nb[:,:3].min(0),nb[:,3:].max(0)]
    scale=min(1e6,10.**np.floor(np.log10(2000000000./max(1.,abs(box).max()))))
    m.update(box=clean(box,9),scale=int(scale))
    if plan.get("embedded_only"): m["embeddedOnly"]=True
    samples=[]
    for z in h.zones:
        if z.kind=='interior': continue
        group,label,color=zone_style(z,len(m['surfaces']),plan.get('groups',[]))
        if not re.fullmatch('[a-zA-Z][a-zA-Z0-9_-]*',group) or not re.fullmatch('#[0-9a-fA-F]{6}',color):
            raise ValueError("Invalid zone style")
        ids,p,blob=surface_data(x,quad(h,z),scale)
        if len(p)>0:
            samples.extend([int(ids[len(ids)//u]) for u in (2,3)])
        tag='z'+str(z.ident)
        put(tag,blob)
        zone=dict(key=tag,group=group,label=label,color=color,name=z.name,kind=z.kind,
                  faces=z.count,nodes=len(ids),box=clean(bounds(p)),center=clean(p.mean(0)))
        if group=='fin':
            n=np.linalg.eigh(np.cov(p.T))[1][:,0]
            if n[0]<0: n *= -1.
            zone['normal']=clean(n,9)
        m['surfaces'].append(zone)
    if not m['surfaces']: raise ValueError('No physical or outer boundary faces')
    physical=[s for s in m['surfaces'] if s['group']!='far']
    m['physical']=clean(union(physical or m['surfaces']))
    m['source']=sample_file(h,samples)
    specs=plan.get('cuts') or default_cuts(m['physical'])
    if not specs: raise ValueError('At least one section required')
    planes=np.stack([basis(s['axis'],s.get('at',0.)) for s in specs])
    if not np.isfinite(planes).all(): raise ValueError('Invalid section')
    say(f'{len(m["surfaces"])} boundary zones, scanning faces for {len(planes)} planes')
    fb,data=extract(h,planes)
    put('groupsIndex',compress(encode_index(nb),encode_index(fb)))
    m['source'].update(nb=len(nb),fb=len(fb))
    for i,(spec,b,raw) in enumerate(zip(specs,planes,data)):
        s=dict(spec)
        pos=float(b[9])
        s.update(key='p'+str(i),at=int(pos) if pos.is_integer() else pos,basis=clean(b,12),layers=[])
        parts=[]
        for kind,arrays in sorted(raw.items()):
            seg=segment_data(np.concatenate(arrays),scale)
            if not len(seg): continue
            verts,ends=paired_wires(seg)
            parts.extend([pack(verts),pack(ends)])
            s['layers'].append([kind,len(verts),len(seg)])
        if not any(l[0]==0 for l in s['layers']):
            if plan.get('cuts'): raise ValueError('No interior intersections for '+str(spec))
            continue
        put(s['key'],compress(*parts))
        m['cuts'].append(s)
        say(f'{s["label"]} / {sum(l[2] for l in s["layers"]):,} segments')
        raw.clear()
    if not m['cuts']: raise ValueError('No valid section through fluid, set --plan')
    if h.stamp!=file_stamp(h.path): raise ValueError("Source changed during extraction")
    say(f'Packed {stream.tell()/1048576:.2f} MiB')
    return m

def assemble(m,stream,target,assets=ASSETS):
    def load(name):
        return (assets/name).read_text(encoding='utf8')
    meta=json.dumps(m,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    body=load('index.html')
    for key in ('style.css','common.js','surface.js','section.js','custom.js','app.js','worker.js','raster.js'):
        token='<!--'+key+'-->'
        if token in body: body=body.replace(token,load(key))
    if m.get("embeddedOnly"):
        body=body.replace('<button id="custom"','<button id="custom" hidden disabled').replace(
            '<button id="probe"','<button id="probe" hidden disabled')
        body=body.replace("$('probe').hidden=!!mode;", "$('probe').hidden=true;")
        body=re.sub(r'<p><b>(取点剖切|自定位置)</b>.*?</p>', '', body)
    a,b=body.replace('<!--CONFIG-->',meta).replace('<!--TITLE-->',html.escape(m['name'])).split('<!--DATA-->')
    stream.seek(0)
    target.write(a.encode('utf8'))
    shutil.copyfileobj(stream,target,1<<20)
    target.write(b.encode('utf8'))

def build(path,out,plan=None,assets=ASSETS,scratch=None):
    h=path if hasattr(path,"face_array") else read_header(path)
    if hasattr(h,"face_array"):
        plan=dict(plan or {},embedded_only=True)
    out=Path(out)
    if not out.parent.is_dir() or out.exists() or out.suffix.lower()!='.html':
        raise ValueError('Choose a new .html path under an existing case folder')
    with TemporaryFile(dir=scratch) as stream:
        m=generate(h,plan or {},stream)
        with out.open('xb') as dst:
            assemble(m,stream,dst,assets)
    print(f'{out} / {out.stat().st_size/1048576:.2f} MiB')
    return m

def reusable_layout(page):
    """Load only display choices from a trusted page. Never reuse angle, source indexing or geometry."""
    with Path(page).open('rb') as stream:
        field=re.search(rb'<script type="application/json" id="config">([^\n]+?)</script>',stream.read(1<<20))
    if field is None: raise ValueError('Missing preview config')
    old=json.loads(field[1])
    groups=[dict(pattern=re.escape(z['name']),id=z['group'],label=z['label'],color=z['color'])
            for z in old['surfaces']]
    cuts=[{k:v for k,v in s.items() if k in ('axis','at','label','spots')} for s in old['cuts']]
    view_keys={'label','mode','dir','up','roll','perspective','target','size','groups','index'}
    views=[{k:a for k,a in v.items() if k in view_keys} for v in old['views']]
    layout=dict(groups=groups,cuts=cuts,views=views)
    if old['model']!=Path(old['name']).stem: layout['model']=old['model']
    return layout

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('msh',type=Path)
    ap.add_argument('html',type=Path)
    layout=ap.add_mutually_exclusive_group()
    layout.add_argument('--plan',type=Path,help='Optional UTF-8 JSON section and view presets')
    layout.add_argument('--reuse-layout',type=Path,help='Reuse the cameras and cuts of a matching local preview, never its mesh or angle')
    ap.add_argument('--angle',type=float,help='Signed deflection in degrees, if not detected from the MSH name')
    ap.add_argument('--scratch',type=Path,help='Existing directory for temporary embedded data')
    ap.add_argument('--embedded-only',action='store_true',help='Hide the file picker when no MSH is retained')
    a=ap.parse_args()
    plan=json.loads(a.plan.read_text(encoding='utf-8-sig')) if a.plan else {}
    if a.reuse_layout: plan=reusable_layout(a.reuse_layout)
    if a.angle is not None: plan['angle']=a.angle
    if a.embedded_only: plan['embedded_only']=True
    build(a.msh,a.html,plan,scratch=a.scratch)

if __name__=='__main__':
    main()
