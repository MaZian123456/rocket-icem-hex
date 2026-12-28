"""Local HEX8 transition repair. Compact, prevalidated patches only. No SciPy required.

Use complete vertex stars plus two rings of face neighbours. Explicitly exclude
protected wall layers, features and prescribed interfaces from free_ids.
Keep a shared global patch-to-node map. Never weld nearby points by distance.
"""
from __future__ import annotations
import numpy as np
from hexcheck import FACES, OPP
from patch_smooth import EDGES, evaluate
from topology import check


def stencils(h, nei):
    """Once per internal face, match its shared ids and four pairs of opposite nodes."""
    i, fi = np.nonzero(nei > np.arange(len(h))[:,None])
    j = nei[i,fi]
    rev = nei[j] == i[:,None]
    if not np.all(rev.sum(axis=1)==1):
        raise ValueError("Expected reciprocal neighbours")
    fj = np.argmax(rev,axis=1)
    mid = h[i[:,None], FACES[fi]]
    other = h[j[:,None], FACES[fj]]
    same = mid[:,:,None] == other[:,None,:]
    if not (np.all(same.sum(1)==1) and np.all(same.sum(2)==1)):
        raise ValueError("Shared quad has inconsistent vertices")
    left = h[i[:,None], OPP[fi]]
    right = h[j[:,None], np.take_along_axis(OPP[fj],np.argmax(same,axis=2),1)]
    return np.stack([left,mid,right],axis=1)


def penalty(x, links, target=1.5, beta=1., edge_weight=.25):
    """Return cost, analytic derivative w.r.t. x, peak span ratio, peak paired-edge ratio.

    The two centre differences use the same shared quad, so sum the two reaction
    terms there. For the edge term share the cost equally among the four pairs.
    """
    if not (np.isfinite([target,beta,edge_weight]).all() and target>1 and beta>=0 and edge_weight>=0):
        raise ValueError("Expected finite target above one and nonnegative penalties")
    if not len(links):
        return 0., np.zeros_like(x,dtype=float), 1., 1.
    p = np.asarray(x,dtype=float)[links]
    u = p[:,0]-p[:,1]
    v = p[:,2]-p[:,1]
    def term(u,v):
        lu = (u*u).sum(axis=-1)
        lv = (v*v).sum(axis=-1)
        if not (np.isfinite(lu).all() and np.isfinite(lv).all() and min(lu.min(),lv.min())>0):
            raise ValueError("Invalid edge or centroid spacing")
        z = .5*(np.log(lu)-np.log(lv))
        t = np.maximum(0.,np.abs(z)-np.log(target))
        s = t*t
        scale = 2*t*(1+2*beta*s)*np.sign(z)
        return (float((s*(1+beta*s)).sum()), (scale/lu)[...,None]*u,
                -(scale/lv)[...,None]*v, float(np.exp(abs(z).max())))
    cf, df, ef, mf = term(u.mean(1),v.mean(1))
    ce, de, ee, me = term(u,v)
    gu = .25*(df[:,None]+edge_weight*de)
    gv = .25*(ef[:,None]+edge_weight*ee)
    grad = np.zeros_like(x,dtype=float)
    for k,g in enumerate((gu,-gu-gv,gv)):
        np.add.at(grad,links[:,k],g)
    return cf+.25*edge_weight*ce,grad,mf,me


def repair(points,cells,neighbors,free_ids,*,target=1.5, beta=1., edge_weight=.25,
           step_limit=.18,steps=12,halvings=8,min_d=0.):
    """Return a copy and an audit trail. A zero-step result means no safe descent found.

    Strictly preserve the patch quality minima, extreme elongation and volume jump.
    This conservative pass does not replace reblocking or global validation.
    """
    if not (isinstance(steps,int) and steps>0 and isinstance(halvings,int) and halvings>=0
            and np.isfinite(step_limit) and 0<step_limit<=1 and np.isfinite(min_d) and 0<=min_d<=1):
        raise ValueError("Invalid repair controls")
    x = np.asarray(points)
    h = np.asarray(cells)
    n = np.asarray(neighbors)
    ids = np.asarray(free_ids)
    if (x.ndim!=2 or x.shape[1]!=3 or x.dtype.kind not in 'fiu' or not np.isfinite(x).all()
        or ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or ids.min()<0
        or ids.max()>=len(x) or len(np.unique(ids))!=len(ids) or n.dtype.kind!='i'):
        raise ValueError("Invalid coordinates, free ids or signed neighbours")
    check(h,len(x),expected_neighbors=n)
    x = np.array(x,dtype=float,copy=True)
    h = h.astype(np.int64,copy=False)
    n = n.astype(np.int64,copy=False)
    if np.isin(ids,h[(n<0).any(axis=1)]).any():
        raise ValueError("Free nodes touch a physical or cut boundary cell; expand the patch")
    links = stencils(h,n)
    i,j = h[:,EDGES].reshape(-1,2).T
    def state(a):
        q = evaluate(a,h,n,min_d)
        v,grad,peak,edge = penalty(a,links,target,beta,edge_weight)
        q.update(energy=v,peak_ratio=peak,peak_edge=edge)
        return q,grad
    best,g = state(x)
    history = [dict(step=0.,**best)]
    for _ in range(steps):
        if best["energy"]<1.e-22:
            break
        lengths = np.linalg.norm(x[i]-x[j],axis=1)
        short = np.full(len(x),np.inf)
        np.minimum.at(short,i,lengths)
        np.minimum.at(short,j,lengths)
        # Scale on each node's shortest edge. Normalise without a length-unit constant.
        rad = short[ids,None]
        move = -g[ids]*rad
        scale = np.linalg.norm(move,axis=1).max()
        if not np.isfinite(scale) or scale<1.e-15:
            break
        move *= rad*(step_limit/scale)
        for cut in range(halvings+1):
            step = 2.**(-cut)
            a = x.copy()
            a[ids] += step*move
            try:
                with np.errstate(over="raise",divide="raise",invalid="raise"):
                    score,grad = state(a)
            except (ValueError,FloatingPointError,ZeroDivisionError):
                continue
            if score["energy"]>=best["energy"]*(1.-1.e-9):
                continue
            if any(score[k]<best[k]-1.e-12 for k in ("min_D27","min_scaled","min_OQ","mean_OQ")):
                continue
            if any(score[k]>best[k]*(1.+1.e-12) for k in
                   ("peak_ratio","peak_edge","max_radius_depth","max_jump","below_half")):
                continue
            x,best,g = a,score,grad
            history.append(dict(step=step,**best))
            break
        else:
            break
    return x,dict(accepted=len(history)-1,changed_nodes=int(np.any(x!=points,axis=1).sum()),history=history)
