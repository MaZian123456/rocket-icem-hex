"""Offline preview wire packing. Wrapped int32 deltas, ZigZag, unsigned LEB128, gzip."""
from __future__ import annotations
import base64
import gzip
import numpy as np
from mesh_planes import njit, numba

@njit
def _fast(z):
    buf=np.empty(5*len(z),np.uint8)
    i=0
    for k in range(len(z)):
        n=int(z[k])
        while n>=128:
            buf[i]=(n&127)|128
            i+=1
            n>>=7
        buf[i]=n
        i+=1
    return buf[:i]

def pack(a):
    a=np.ascontiguousarray(a,dtype=np.int32)
    d=a.copy()
    d[1:]-=a[:-1]
    d=d.ravel()
    z=((d<<1)^(d>>31)).view(np.uint32)
    if numba is not None:
        return _fast(z).tobytes()
    # Vectorized reference path for small cases without numba.
    b=np.empty((len(z),5),dtype=np.uint8)
    valid=np.empty_like(b,dtype=bool)
    for k in range(5):
        valid[:,k]=True if k==0 else z>0
        b[:,k]=(z&127)|((z>=128).astype(np.uint8)<<7)
        z>>=7
    return b[valid].tobytes()

def compress(*parts,level=4):
    return base64.b64encode(gzip.compress(b''.join(parts),compresslevel=level,mtime=0)).decode('ascii')

def morton(a):
    # Locality, including at the small end of a stretched boundary layer.
    def separate(t):
        x=t.astype(np.uint64)
        for k,mask in [(16,0x0000ffff0000ffff),(8,0x00ff00ff00ff00ff),
                       (4,0x0f0f0f0f0f0f0f0f),(2,0x3333333333333333),(1,0x5555555555555555)]:
            x=(x|(x<<k))&np.uint64(mask)
        return x
    p=a.astype(np.int64)
    p=(p[:,:2]+p[:,2:])//2 + 2147483648
    key=(separate(p[:,0])<<1)|separate(p[:,1])
    return np.argsort(key,kind='stable')

def segment_data(data,scale):
    # Idempotent canonicalization, with degenerate and repeated segments removed.
    seg=np.rint(data*scale).astype(np.int32)
    reverse=(seg[:,0]>seg[:,2]) | ((seg[:,0]==seg[:,2]) & (seg[:,1]>seg[:,3]))
    seg[reverse]=seg[reverse][:,[2,3,0,1]]
    seg=seg[(seg[:,0]!=seg[:,2])|(seg[:,1]!=seg[:,3])]
    seg=seg[morton(seg)]
    if len(seg):
        good=np.any(seg[1:]!=seg[:-1],axis=1)
        if not good.all(): seg=seg[np.r_[True,good]]
    return seg

def surface_data(xyz,q,scale):
    ids,idx=np.unique(q[:,:4].ravel(),return_inverse=True)
    if ids[0]<1 or ids[-1]>len(xyz): raise ValueError('Invalid surface node index')
    pos=1000.*xyz[ids-1]
    return ids,pos,compress(pack(np.rint(pos*scale)),pack(idx.reshape(-1,4)))

