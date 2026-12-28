"""Extract planar sections from cyclic Fluent quadrilateral faces, units in mm."""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np
from msh_audit import read_header, njit

try:
    import numba
except ImportError:
    numba=None

TOL=1.e-7
STRIDE=2048

def coords(h):
    if hasattr(h, "points_m"): return h.points_m
    return np.memmap(h.path,dtype='<f8',mode='r',offset=h.xyz,shape=(h.nodes,3))

def quad(h,z):
    if hasattr(h, "face_array"): return h.face_array(z)
    return np.memmap(h.path,dtype='<i4',mode='r',offset=z.offset,shape=(z.count,6))

def basis(axis,offset=0.):
    if axis=='X': u,v,n=(0,1,0),(0,0,1),(1,0,0)
    elif axis=='Y': u,v,n=(1,0,0),(0,0,1),(0,1,0)
    elif axis=='Z': u,v,n=(1,0,0),(0,1,0),(0,0,1)
    else:
        t=math.radians(float(axis))
        a,b=math.cos(t),math.sin(t)
        u,v,n=(1.,0.,0.),(0.,a,b),(0.,-b,a)
    return np.array([*u,*v,*n,float(offset)],dtype=np.float64)

def bounds(x):
    return np.array([x.min(axis=0),x.max(axis=0)]).ravel()

def node_boxes(x,k=STRIDE):
    parts=[]
    for i in range(0,len(x),k*256):
        p=x[i:i+k*256]
        ii=np.arange(0,len(p),k)
        parts.append(np.column_stack([np.minimum.reduceat(p,ii,axis=0),
                                      np.maximum.reduceat(p,ii,axis=0)]))
    return np.concatenate(parts)*1000.

@njit
def _cut(xyz,q,planes,step,eps):
    # A half-open section uses S<0 and S>=0, snapping roundoff on the plane to 0.
    # Emit an intersection segment per face, two for an ambiguous saddle.
    nb=(len(q)+step-1)//step
    boxes=np.empty((nb,6),np.float64)
    p=np.empty((step,4,3),np.float64)
    seg=np.empty((min(65536,len(q)*2+1),5),np.float64)
    d=np.empty(4,np.float64)
    uv=np.empty((4,2),np.float64)
    size=0
    for box in range(nb):
        lo=box*step
        m=min(step,len(q)-lo)
        for k in range(3):
            boxes[box,k]=1.e300
            boxes[box,k+3]=-1.e300
        for j in range(m):
            for k in range(4):
                idx=q[lo+j,k]-1
                if idx<0 or idx>=len(xyz):
                    raise ValueError("Bad quad index in MSH")
                for c in range(3):
                    w=1000.*xyz[idx,c]
                    p[j,k,c]=w
                    boxes[box,c]=min(boxes[box,c],w)
                    boxes[box,c+3]=max(boxes[box,c+3],w)
        for h in range(len(planes)):
            b=planes[h]
            v0=-b[9]
            v1=-b[9]
            for c in range(3):
                a=b[c+6]*boxes[box,c]
                z=b[c+6]*boxes[box,c+3]
                v0+=min(a,z)
                v1+=max(a,z)
            if v0>eps or v1 < -eps: continue
            for j in range(m):
                mask=0
                for k in range(4):
                    s=p[j,k,0]*b[6]+p[j,k,1]*b[7]+p[j,k,2]*b[8]-b[9]
                    d[k]=0. if abs(s)<=eps else s
                    if d[k]<0.: mask |= 1<<k
                if mask==0 or mask==15: continue
                n=0
                for k in range(4):
                    r=(k+1)&3
                    if (d[k]<0.)==(d[r]<0.): continue
                    t=d[k]/(d[k]-d[r])
                    u=0.
                    v=0.
                    for c in range(3):
                        w=p[j,k,c]+t*(p[j,r,c]-p[j,k,c])
                        u+=w*b[c]
                        v+=w*b[3+c]
                    uv[n,0]=u
                    uv[n,1]=v
                    n+=1
                if size+2>len(seg):
                    tmp=np.empty((len(seg)*2+4,5),np.float64)
                    tmp[:size,:]=seg[:size,:]
                    seg=tmp
                start=0
                if n==4 and d[0]*d[2]<d[1]*d[3]: start=1
                for i in range(start,start+n,2):
                    a=i&3
                    z=(i+1)&3
                    if abs(uv[a,0]-uv[z,0])+abs(uv[a,1]-uv[z,1]) < eps: continue
                    seg[size,0]=h
                    seg[size,1:3]=uv[a,:]
                    seg[size,3:5]=uv[z,:]
                    size+=1
    return boxes,seg[:size]

def mesh_kind(z):
    if z.kind=='interior': return 0
    if z.name.upper().startswith('FAR') or z.kind in ('pressure-far-field','symmetry'): return 2
    if z.name.upper().startswith('CAP') or z.kind!='wall': return 3
    return 1

def _numpy_cut(xyz,q,planes,step,eps):
    """Vectorized path for an environment with only NumPy. One face window at a time."""
    ids=q[:,:4]
    if ids.min()<=0 or ids.max()>len(xyz):
        raise ValueError("Bad quad index in MSH")
    p=xyz[ids-1]*1000.
    at=np.arange(0,len(p)*4,4*step)
    raw=p.reshape(-1,3)
    boxes=np.column_stack((np.minimum.reduceat(raw,at,axis=0),np.maximum.reduceat(raw,at,axis=0)))
    groups=[]
    for i,b in enumerate(planes):
        lo=boxes[:,:3]*b[6:9]
        hi=boxes[:,3:]*b[6:9]
        take=(np.minimum(lo,hi).sum(axis=1)<=b[9]+eps)&(np.maximum(lo,hi).sum(axis=1)>=b[9]-eps)
        if not take.any(): continue
        a=p[np.repeat(take,step)[:len(p)]]
        d=a[:,:,0]*b[6]+a[:,:,1]*b[7]+a[:,:,2]*b[8]-b[9]
        d[np.abs(d)<=eps]=0.
        crossing=(d.min(1)<0.)&(d.max(1)>=0.)
        if not crossing.any(): continue
        a=a[crossing];d=d[crossing]
        sign=d<0.
        rows,k=np.nonzero(sign!=sign[:,[1,2,3,0]])
        r=(k+1)%4
        t=d[rows,k]/(d[rows,k]-d[rows,r])
        x=a[rows,k];x=x+t[:,None]*(a[rows,r]-x)
        uv=np.column_stack([x[:,0]*b[c]+x[:,1]*b[c+1]+x[:,2]*b[c+2] for c in (0,3)])
        times=np.bincount(rows,minlength=len(a))
        saddle=(times==4)&(d[:,0]*d[:,2]<d[:,1]*d[:,3])
        if saddle.any():
            start=(np.cumsum(times)[saddle]-4)[:,None]
            uv[start+np.arange(4)]=uv[start+np.array([1,2,3,0])]
        seg=uv.reshape(-1,4)
        seg=seg[np.abs(seg[:,:2]-seg[:,2:]).sum(axis=1)>=eps]
        if len(seg): groups.append(np.column_stack((np.full(len(seg),i),seg)))
    return boxes,np.concatenate(groups) if groups else np.empty((0,5))


def extract(h,planes,progress=None):
    xyz=coords(h)
    planes=np.ascontiguousarray(planes,np.float64).reshape(-1,10)
    result=[defaultdict(list) for _ in planes]
    boxes=[]
    total=0
    kernel=_cut if numba is not None else _numpy_cut

    for z in h.zones:
        f=quad(h,z)
        typ=mesh_kind(z)
        for start in range(0,z.count,STRIDE*256):
            fbatch=f[start:start+STRIDE*256]
            b,seg=kernel(xyz,fbatch,planes,STRIDE,TOL)
            boxes.append(b)
            if len(seg):
                index=seg[:,0].astype(np.int32)
                for j in np.flatnonzero(np.bincount(index)):
                    result[j][typ].append(seg[index==j,1:])
            total+=len(fbatch)
            if progress: progress(total,h.faces)
    return np.concatenate(boxes),result


