"""Guarded smoothing of a small, compact, prevalidated HEX8 patch. NumPy, optional Numba.
Input ids are local and zero-based. No input array is changed. Invalid cells require repair first.
"""
from __future__ import annotations
import numpy as np
import topology
from hexcheck import audit
from fv_quality import cell_values, pairs

EDGES = np.array([(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
                  (0,4),(1,5),(2,6),(3,7)])

def evaluate(x,h,nei,min_d):
    check = audit(x,h,min_d=min_d)
    if not check['geometry_pass']:
        raise ValueError("Fix topology, volume, Jacobian or D27 before smoothing")
    centres=np.empty((len(h),5))
    vals=cell_values(x,h,centres)
    scores=pairs(x,h,nei,centres,0)
    q=scores[:,0]
    if not (np.isfinite(vals).all() and np.isfinite(scores).all() and
            np.isfinite(centres).all() and vals[:,:2].min()>0 and q.min()>0):
        raise ValueError("Invalid face pyramid, volume, centre or orthogonality")
    m=check['minimum']
    return dict(min_D27=m['D27'],min_scaled=m['min_scaled_corner_J'],
                min_OQ=float(q.min()),mean_OQ=float(q.mean()),below_half=int((q<.5).sum()),
                loss=float(((1-q)**2).mean()),max_jump=float(scores[:,2].max()),
                max_radius_depth=float(vals[:,2].max()))

def better(before,after):
    # Compare every accepted trial to the current patch, not to the first iteration.
    eps=1.e-12
    return (all(after[k]>=before[k]-eps for k in ('min_D27','min_scaled','min_OQ','mean_OQ'))
            and all(after[k]<=before[k]*(1.+eps) for k in ('max_radius_depth','max_jump','below_half'))
            and after['loss']<before['loss']-1.e-15)

def smooth(points,cells,neighbors,free_ids,*,steps=4,min_d=0.,step_limit=.25,halvings=5):
    """Return (new_points, report). Supply *only* unconstrained node ids.
    All nodes of exterior cells, including cells touching a cut through a face, are locked.
    Keep complete stars around free nodes. Use a fresh final check on the assembled mesh.
    """
    if not (isinstance(steps,int) and 0<steps and isinstance(halvings,int) and halvings>=0
            and np.isfinite(step_limit) and 0<step_limit<=1):
        raise ValueError("Invalid iteration controls")
    if np.asarray(points).dtype.kind not in "fiu":
        raise ValueError("Expected real coordinates")
    x=np.array(points,dtype=np.float64,copy=True)
    h=np.asarray(cells)
    nei=np.asarray(neighbors)
    ids=np.asarray(free_ids)
    if (x.ndim!=2 or x.shape[1]!=3 or nei.dtype.kind!='i'
        or ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or ids.min()<0
        or ids.max()>=len(x) or len(np.unique(ids))!=len(ids)):
        raise ValueError("Expected N by 3 points, a signed neighbour table and unique free node ids")
    topology.check(h,len(x),expected_neighbors=nei)
    h=h.astype(np.int64,copy=False)
    nei=nei.astype(np.int64,copy=False)
    # Freezing whole boundary-adjacent cells keeps both the first heights and the
    # face-normal/centre-to-centre checks at the exterior of this patch unchanged.
    frozen=np.zeros(len(x),bool)
    frozen[h[np.any(nei<0,axis=1)]]=True
    if frozen[ids].any():
        raise ValueError("Free node touches a boundary cell. Enlarge the patch or narrow the free set.")
    i,j=np.unique(np.sort(h[:,EDGES].reshape(-1,2),axis=1),axis=0).T
    a,b=np.r_[i,j],np.r_[j,i]
    count=np.bincount(a,minlength=len(x)).astype(float)
    best=evaluate(x,h,nei,min_d)
    history=[dict(step=0.,**best)]
    for _ in range(steps):
        edge=x[b]-x[a]
        smallest=np.full(len(x),np.inf)
        np.minimum.at(smallest,a,np.linalg.norm(edge,axis=1))
        delta=np.zeros_like(x)
        np.add.at(delta,a,edge)
        direction=delta[ids]/count[ids,None]
        size=np.linalg.norm(direction,axis=1)
        scale=np.divide(smallest[ids]*step_limit,size,out=np.ones_like(size),where=size>0)
        move=direction*np.minimum(1.,scale)[:,None]
        if not np.any(move):
            break
        for cut in range(halvings+1):
            trial=x.copy()
            factor=2.**(-cut)
            trial[ids]+=move*factor
            try:
                with np.errstate(over='raise',invalid='raise',divide='raise'):
                    score=evaluate(trial,h,nei,min_d)
            except (ValueError,FloatingPointError,ZeroDivisionError):
                continue
            if better(best,score):
                x,best=trial,score
                history.append(dict(step=factor,**best))
                break
        else:
            break
    return x, dict(accepted=len(history)-1,history=history,
                   changed_nodes=int(np.any(x!=points,axis=1).sum()))

