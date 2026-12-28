"""Regression tests for growth limits, shared-sheet budgets and directed HEX8 paths."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from transition_law import bridge, bridge_sheet, common_counts, sheet_cost
from pitch_audit import measure, from_file, from_plan
from hexcheck import FACES
from block_sheets import mapped_sheets, marginal_cost

def cube_line():
    x=np.array([[a,b,c] for a in (0.,1.,5.,7.) for b,c in ((0.,0.),(1.,0.),(1.,1.),(0.,1.))])
    # A cyclic corner permutation of the middle cell changes its local indices.
    h=np.arange(8,dtype='i4')[None,:]+4*np.arange(3,dtype='i4')[:,None]
    h[1]=h[1,[1,2,3,0,5,6,7,4]]
    n=np.full((3,6),-2,'i4')
    for j in range(2):
        n[j,5]=j+1
        n[j+1,4]=j
    return x,h,n

class Tests(unittest.TestCase):
    def test_paired_gradient(self):
        from transition_patch import stencils,penalty
        x,h,n=cube_line()
        links=stencils(h,n)
        self.assertEqual(links.shape,(2,3,4))
        cost,d,p,e=penalty(x,links,1.45)
        self.assertAlmostEqual(e,4.)
        self.assertAlmostEqual(p,4.)
        rng=np.random.default_rng(33)
        x+=.023*rng.normal(size=x.shape)
        cost,d,p,e=penalty(x,links,1.45)
        self.assertGreater(cost,0.)
        np.testing.assert_allclose(d.sum(0),0.,atol=1.e-12)
        for _ in range(5):
            v=rng.normal(size=x.shape)
            a=penalty(x+1.e-6*v,links,1.45)[0]
            b=penalty(x-1.e-6*v,links,1.45)[0]
            self.assertAlmostEqual((a-b)/2.e-6,float((d*v).sum()),places=6)
        n[1,4]=-2
        with self.assertRaises(ValueError):
            stencils(h,n)

    def test_local_repair(self):
        from mapped import assemble
        from transition_patch import repair
        k,j,i=np.indices((5,5,5),dtype=float)
        mesh=assemble([np.stack((i,j,k),axis=-1)],[["wall"]*6],[],0.)
        v=mesh.grids[0][2,2,2]
        start=mesh.xyz.copy()
        start[v,0]+=.545
        saved=start.copy()
        y,r=repair(start,mesh.hex,mesh.nei,[v],target=1.38,steps=8)
        self.assertGreater(r["accepted"],0)
        self.assertEqual(r["changed_nodes"],1)
        self.assertTrue(np.array_equal(start,saved))
        self.assertLess(abs(y[v,0]-2.),.19)
        self.assertLess(r["history"][-1]["peak_edge"],r["history"][0]["peak_edge"])
        for a,b in zip(r["history"],r["history"][1:]):
            self.assertGreaterEqual(b["min_D27"],a["min_D27"]-1.e-12)
            self.assertGreaterEqual(b["min_OQ"],a["min_OQ"]-1.e-12)
            self.assertLess(b["energy"],a["energy"])
        json.dumps(r,allow_nan=False)
        alt,_=repair(start*.001,mesh.hex,mesh.nei,[v],target=1.38,steps=8)
        np.testing.assert_allclose(alt*1000,y,atol=1.e-10)
        keep,stats=repair(mesh.xyz,mesh.hex,mesh.nei,[v])
        np.testing.assert_array_equal(keep,mesh.xyz)
        self.assertEqual(stats['accepted'],0)
        for bad in ([v,v],[mesh.grids[0][2,2,1]],[-1],[]):
            with self.assertRaises(ValueError):
                repair(start,mesh.hex,mesh.nei,bad)

    def test_shared_growth(self):
        lines=[(714697.,790.,29524.641),(763700.,425.,29760.)]
        allowed=common_counts(lines,1.45,1,50)
        self.assertNotIn(32,allowed)
        self.assertIn(39,allowed)
        for n in (allowed[0],39,49):
            for length,a,b in lines:
                y=bridge(length,a,b,n)
                t=np.diff(y)
                self.assertEqual(y[-1],length)
                self.assertTrue(np.all(t>0.))
                np.testing.assert_allclose(t[[0,-1]],[a,b],rtol=1.e-10)
                self.assertLessEqual(np.max(t[1:]/t[:-1]),1.4500000001)
                np.testing.assert_allclose(bridge(length,b,a,n),length-y[::-1],atol=2.e-8)
        np.testing.assert_array_equal(bridge(3.,1.,1.,3,1.),[0.,1.,2.,3.])
        np.testing.assert_allclose(bridge(2.,2.,2.,1),[0.,2.])
        self.assertEqual(common_counts([(5.,1.,1.),(7.,1.,1.)],n_max=8),[])
        for args in [(1.,1.,4.,2),(9.,1.,3.,2),(0.,1.,1.,2),(7.,1.,4.,3,1.8)]:
            with self.assertRaises(ValueError):
                bridge(*args)

    def test_recount(self):
        z=sheet_cost([[0,1,2],[3,1,0]],[5,6,7,4],{1:4,0:3})
        self.assertEqual(z['before'],330)
        self.assertEqual(z['after'],132)
        self.assertEqual(z['delta'],-198)

    def test_column(self):
        x,h,n=cube_line()
        start=np.array([[0,4]],'i4')
        r=measure(x,h,n,start,5)
        self.assertEqual(r["pairs"],2)
        for field in ("pitch","thickness","volume"):
            self.assertAlmostEqual(r[field]["max"],4.)
        self.assertEqual(r["largest_outward"],2.)
        self.assertEqual(r["largest_inward"],4.)
        self.assertEqual(r["worst"]["inner_cell"],1)
        self.assertEqual(r["worst"]["edge_out"],1.)
        self.assertEqual(r["worst"]["edge_in"],4.)
        u=measure(x,h,n,np.array([[2,5]]),3,window=(4.,6.),volumes=np.array([1.,4.,2.]))
        self.assertEqual(u["pairs"],1)
        self.assertAlmostEqual(u["pitch"]["max"],2.)
        with self.assertRaises(ValueError):
            measure(x,h,n,np.array([[1,4]],'i4'),3)
        with self.assertRaises(ValueError):
            measure(x,h,n,start,3,window=(15.,20.))
        n[1,4]=-1
        with self.assertRaises(ValueError):
            measure(x,h,n,start,3)

    def test_corner_pair_not_mean(self):
        x,h,n=cube_line()
        x[8,0]=5.75
        r=measure(x,h,n,np.array([[0,4]],'i4'),3)
        self.assertAlmostEqual(r["pitch"]["max"],4.75)
        self.assertEqual(r["worst"]["node"],4)
        self.assertAlmostEqual(r["thickness"]["max"],4.1875)
        curve=r["peak_line"]
        self.assertEqual(curve["node_ids"],[0,4,8,12])
        np.testing.assert_allclose(curve["lengths"],[1.,4.75,1.25])

    def test_expansion_all_faces(self):
        from hex_expansion import measure as er
        x,h,n=cube_line()
        ans,values,slots=er(x,h,n,return_cells=True)
        np.testing.assert_allclose(values,[4.,4.,2.])
        self.assertEqual(ans["greater_than"]["3"],2)
        self.assertEqual(ans["peak"]["cells"],[0,1])
        self.assertEqual(ans["peak"]["thicknesses"],[1.,4.])
        self.assertEqual(ans["maximum"],4.)
        np.testing.assert_allclose(ans["peak"]["centre"],[1.,.5,.5])
        one=er(x[:8],h[:1],np.full((1,6),-1,dtype="i4"))
        self.assertEqual(one["minimum"],1.)
        self.assertIsNone(one["peak"])
        n[1,4]=-2
        with self.assertRaises(ValueError):
            er(x,h,n)

    def test_dense_bridge(self):
        # Shared spacing along the whole interface, including reversed directions.
        u=np.linspace(0.,1.,31)
        lines=np.stack([714697.+1350.*u,790.+25.*u,29524.641+1468.*u],axis=1)
        lines[::2,1:]=lines[::2,2:0:-1]
        options=common_counts(lines,n_max=66)
        self.assertIn(39,options)
        for n in (options[0],39):
            output=bridge_sheet(lines,n,chunk=5)
            ref=np.array([bridge(*row,n) for row in lines])
            np.testing.assert_allclose(output,ref,rtol=5.e-12,atol=1.e-7)
            ds=np.diff(output,axis=1)
            self.assertAlmostEqual(float(np.max(abs(output[:,-1]-lines[:,0]))),0.)
            self.assertLessEqual(np.abs(np.diff(np.log(ds),axis=1)).max(),np.log(1.45000001))
        np.testing.assert_array_equal(bridge_sheet([[4,1,1],[8,2,2]],4,1.),[[0,1,2,3,4],[0,2,4,6,8]])
        np.testing.assert_array_equal(bridge_sheet([[8,8,8]],1),[[0,8]])
        # A small final pitch on a long, reversed line can absorb a rounding residual.
        rev=[161786.88786304637,11233.954572446308,1.85043062087995]
        ya=bridge(*rev,31,1.6487397439037101)
        yb=bridge_sheet([rev],31,1.6487397439037101)[0]
        np.testing.assert_allclose(np.diff(ya)[[0,-1]],rev[1:],rtol=1.e-10)
        np.testing.assert_allclose(yb,ya,rtol=1.e-11)
        with self.assertRaises(ValueError):
            bridge_sheet(lines,5)
        with self.assertRaises(ValueError):
            common_counts([[4,1,0]])
        with self.assertRaises(ValueError):
            bridge_sheet(lines,39,chunk=0)

    def test_sheets(self):
        # Second block reverses local J and K, both shared tangents flip.
        c=np.array([[0,1,2,3,4,5,6,7],[7,9,5,8,3,11,1,10]],dtype='i4')
        w=np.array([[4,5,6],[4,5,6]])
        ix,orient,n,twist,m=mapped_sheets(c,w,"tensor")
        np.testing.assert_array_equal(ix,[[0,1,2],[3,1,2]])
        np.testing.assert_array_equal(orient,[[1,1,1],[1,-1,-1]])
        self.assertFalse(twist.any())
        self.assertEqual(m,20)
        np.testing.assert_array_equal(marginal_cost(ix,n),[30,48,40,30])
        self.assertEqual(sheet_cost(ix,n,{0:3,1:4})["after"],168)
        cyclic=c[:,[0,1,3,2,4,5,7,6]]
        for a,b in zip((ix,orient,n,twist),mapped_sheets(cyclic.astype(np.int64)+2**35,w)[:4]):
            np.testing.assert_array_equal(a,b)
        w[1,2]=8
        with self.assertRaises(ValueError):
            mapped_sheets(c,w,"tensor")
        w[1,2]=6
        c[1,1]=7
        with self.assertRaises(ValueError):
            mapped_sheets(c,w,"tensor")

    def test_ribbon(self):
        from band_shift import fade,share,propose
        # Off-axis cylinder, four radii and six rows. Interval jumps from 10 to 1.
        idx=np.arange(4*6*8).reshape(4,6,8)
        offset=np.array([15.,-27.,2.])
        p=np.empty(idx.shape+(3,),float)
        angle=np.arange(8)*np.pi/4 + .002*np.arange(6)[:,None]
        r=np.arange(12.,8.,-1)[:,None,None]
        p[...,0]=np.cos(angle)*r
        p[...,1]=np.sin(angle)*r
        p[...,2]=np.array([-12.,-6.,0.,10.,11.,12.])[None,:,None]
        x=p.reshape(-1,3)+offset
        original=x.copy()
        opts=dict(axis=[0,0,2],origin=offset)
        ix,m,report=propose(x,idx,2,[],[.23,.045],fade(4,2),**opts)
        self.assertEqual(report['moving'],48)
        np.testing.assert_equal(x,original)
        self.assertLess(report['station_peak_after'][0],report['station_peak_before'][0]*.31)
        np.testing.assert_allclose(np.linalg.norm((m-offset)[:,:2],axis=1),
                                   np.linalg.norm((x[ix]-offset)[:,:2],axis=1),atol=2.e-12)
        self.assertEqual(report['station_peak_after'][-1],report['station_peak_before'][-1])
        ok=np.zeros(len(x),bool)
        ok[ix[0]]=True
        with self.assertRaises(ValueError):
            propose(x,idx,2,[],[.23,.045],fade(4,2),protected=ok,**opts)
        with self.assertRaises(ValueError):
            propose(x,idx,2,[],[.23,.045],fade(4,2))
        with self.assertRaises(ValueError):
            propose(x,idx[:,:,np.r_[0:8,0]],2,[],[.23],fade(4,2),**opts)
        with self.assertRaises(ValueError):
            propose(x,idx,2,[],[.23,.1,.02],fade(4,2),**opts)

    def test_plane_ribbon(self):
        from band_shift import fade,share,propose
        idx=np.arange(4*6*3).reshape(4,6,3)
        p=np.zeros(idx.shape+(3,),float)
        p[...,0]=np.arange(4)[:,None,None]
        p[...,1]=np.array([0.,1.,2.,12.,22.,32.])[None,:,None]
        p[...,2]=np.arange(3)
        x=p.reshape(-1,3)
        d=float(share(1.,10.,2.))
        self.assertAlmostEqual((1-d)*10./(1+10*d),2.)
        # The join is fixed on both sides. Move earlier stations in reverse order.
        ids,v,stats=propose(x,idx[:,::-1],3,[d],[],fade(4,1),kind="plane")
        self.assertTrue(np.all(v[:,0]==x[ids,0]))
        self.assertEqual(len(ids),9)
        np.testing.assert_allclose(v[:3,1],12.-10*d)
        np.testing.assert_equal(share([1.,3.],[1.,6.],2.),[0.,0.])
        for a,b,g in ((-1,2,1),(1,2,.9),(2,1,1),(1,np.nan,2)):
            with self.assertRaises(ValueError):
                share(a,b,g)
        with self.assertRaises(ValueError):
            propose(x,idx,2,[],[d],[1,.65,.72,0],kind="plane")

    def test_reversed_cycle(self):
        # Two blocks form a topologically twisted loop. Detect nonorientable bias.
        c=np.array([[0,1,2,3,4,5,6,7],[1,2,3,0,5,6,7,4]])
        ix,ori,n,twist,m=mapped_sheets(c,np.ones((2,3),int),"tensor")
        self.assertTrue(twist[ix[0,1]])
        self.assertFalse(twist[ix[0,2]])

    def test_msh(self):
        from duct_pilot import make_duct,analytic_tin
        from export_pilot import export
        mesh=make_duct(nx=5,n=4,nr=8)
        types={"PORT_A":"pressure-inlet","PORT_B":"pressure-outlet","WALL_DUCT":"wall"}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'project'
            export(mesh,analytic_tin(),p,types)
            result=from_file(p/'grid.msh',tmp,'PORT_A',8,reserve_gib=0.)
            self.assertEqual(result['seeds'],144)
            self.assertEqual(result['pairs'],576)
            self.assertEqual(result['columns'],144)
            self.assertEqual(result['unit'],'m')
            json.dumps(result,allow_nan=False)
            multi=from_plan(p/'grid.msh',tmp,{"A":dict(zone="PORT_A",depth=8),
                                              "B":dict(zone="PORT_B",depth=4)},0.)
            from hex_expansion import from_file as full_field
            audit=full_field(p/'grid.msh',tmp,reserve_gib=0.)
            joint=from_plan(p/'grid.msh',tmp,{"A":dict(zone="PORT_A",depth=8)},0.,expansion=True)
            self.assertEqual(joint['expansion'],audit)
            self.assertEqual(joint['regions']['A'],multi['A'])
            json.dumps(joint,allow_nan=False)
            self.assertEqual(audit["cells"],720)
            self.assertGreaterEqual(audit["maximum"],1.)
            self.assertEqual(multi["A"]["pitch"],result["pitch"])
            self.assertEqual(multi["B"]["pairs"],432)
            import outer_msh
            self.assertEqual(Path(outer_msh.__file__).parent,Path(__file__).parent)
            route=list(types)
            surface=outer_msh.inspect(p/'grid.msh',route,limit=1.02,top=2)
            json.dumps(surface,allow_nan=False)
            self.assertEqual(surface["group_order"],route)
            self.assertEqual(surface["metrics"]["all"]["count"],2*(4*4+4*4*8)+4*4*5)
            self.assertEqual(surface["metrics"]["group_2"]["count"],4*4*5)
            self.assertEqual(surface["metrics"]["group_0"]["count"],144)
            self.assertGreater(surface["metrics"]["seam_faces"]["count"],0)
            u=surface["flagged"]
            self.assertEqual(u["faces"],sum(v["either"] for v in u["by_zone"].values()))
            self.assertGreater(u["components"],0)
            self.assertEqual(u["largest_faces"],u["examples"][0]["faces"])
            self.assertLessEqual(len(u["examples"]),4)
            self.assertGreaterEqual(u["examples"][0]["peak_face_1based"],1)
            self.assertEqual(len(u["examples"][0]["adjacent_faces_1based"]),4)
            v=outer_msh.inspect(p/'grid.msh',route[::-1],limit=1.e8)
            self.assertEqual(v["flagged"]["faces"],0)
            self.assertEqual(v["flagged"]["examples"],[])
            self.assertEqual(v["metrics"]["all"]["width_jump"]["max"],
                             surface["metrics"]["all"]["width_jump"]["max"])
            for invalid in [[],route[:2],route+route,['bad'],'PORT_A']:
                with self.assertRaises(ValueError):
                    outer_msh.inspect(p/'grid.msh',invalid)
            with self.assertRaises(ValueError):
                outer_msh.inspect(p/'grid.msh',route,limit=float('nan'))

if __name__=="__main__":
    unittest.main()
