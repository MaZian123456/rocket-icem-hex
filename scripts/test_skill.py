"""Regression tests for the portable pilot. Run with Python and NumPy. All outputs live in fresh temp folders."""
import unittest
import json
import tempfile
from pathlib import Path
import numpy as np
from duct_pilot import make_duct,analytic_tin
from mapped import assemble, layers, tfi, side,orient
from hexcheck import audit, TENSOR
from export_pilot import export
from verify_pilot import fluent,premesh
from space_plan import estimate

class Checks(unittest.TestCase):
    def setUp(self):
        self.p=np.array([[i,j,k]for k in range(2)for j in range(2)for i in range(2)],float)[TENSOR]
        self.c=np.arange(8).reshape(1,8)
        self.wall=np.column_stack((np.zeros(6,dtype=int),np.arange(6)))

    def test_box_and_first_spacing(self):
        r=audit(self.p,self.c,self.wall,height=1.)
        self.assertTrue(r["geometry_pass"])
        self.assertEqual(r["minimum"]["signed_volume"],1.)
        self.assertEqual(r["wall_height"]["minimum"],1.)
        self.assertEqual(audit(self.p,self.c,self.wall,height=.25)["counts"]["wall_failures"],6)
        self.assertEqual(audit(self.p,self.c,self.wall,height=1.)["minimum"]["D27"],1.)

    def test_invalid_input(self):
        r=audit(self.p,self.c[:,[1,0,3,2,5,4,7,6]])
        self.assertEqual(r["counts"]["negative_volume"],1)
        flat=self.p.copy()
        flat[:,2]=0.
        self.assertEqual(audit(flat,self.c)["counts"]["zero_volume"],1)
        ids=self.c.copy()
        ids[0,0]=1
        self.assertEqual(audit(self.p,ids)["counts"]["repeated_vertex"],1)
        with self.assertRaises(ValueError):
            audit(self.p,self.c+1)
        with self.assertRaises(ValueError):
            audit(self.p,self.c,np.repeat(self.wall,2,axis=0))
        with self.assertRaises(ValueError):
            audit(self.p,self.c.astype(float))

    def test_hidden_fold_between_positive_samples(self):
        v=np.array([[.3393,.1897,.344],[1.0919,-.0369,.4612],[1.3979,1.1649,-.1853],[.1225,.1294,.4411],
                    [.0482,-.2253,.6252],[.8208,-.3882,.9791],[.7118,.8721,1.7614],[.2308,.6253,1.5804]])
        r=audit(v,self.c,depth=4)
        self.assertGreater(r["minimum"]["D27"],0)
        self.assertGreater(r["minimum"]["signed_volume"],0)
        self.assertEqual(r["counts"]["nonpositive_J"],1)
        self.assertFalse(r["geometry_pass"])

    def test_inconclusive_then_positive(self):
        v=np.array([[-.1708,.1762,-.6111],[1.3141,.106,.4541],[1.351,1.5502,.1003],[-.4266,1.1489,-.1117],
                    [.4042,.1658,.4829],[.72,.4491,.8466],[.6088,1.2804,.3498],[.4724,.7592,.6264]])
        r=audit(v,self.c,depth=0)
        self.assertEqual(r["counts"]["unresolved_J"],1)
        self.assertFalse(r["geometry_pass"])
        self.assertTrue(audit(v,self.c,depth=4)["geometry_pass"])

    def test_matching_and_spacing(self):
        v=layers(5.,.25,10)
        self.assertAlmostEqual(v[1],.25)
        self.assertAlmostEqual(v[-1],5.)
        self.assertTrue(np.all(np.diff(v)>0))
        with self.assertRaises(ValueError):
            layers(10.,.25,2,ratio_limit=2.)
        g=np.moveaxis(np.indices((3,4,5),dtype=float),0,-1)[...,::-1]
        seed=g.copy()
        seed[1:-1,1:-1,1:-1]=np.nan
        self.assertTrue(np.allclose(tfi(seed),g))
        t="WALL"
        boundary=[[t,None,t,t,t,t],[None,t,t,t,t,t]]
        links=[(0,1,1,0)]
        other=g+[4.,0.,0.]
        flipped=other.swapaxes(0,1)[::-1]
        a=assemble([g,flipped],boundary,links,1.e-12)
        self.assertEqual(len(a.hex),48)
        self.assertTrue(audit(a.xyz,a.hex)["geometry_pass"])
        with self.assertRaises(ValueError):
            assemble([g,other+[1.e-4,0.,0.]],boundary,links,1.e-8)
        with self.assertRaises(ValueError):
            assemble([g,other],boundary,links*2,1.e-8)
        with self.assertRaises(ValueError):
            assemble([g,other[::-1]],boundary,links,1.e-8)
        with self.assertRaises(ValueError):
            assemble([g,other],boundary,[],1.e-8)

    def test_duct_and_corruption(self):
        a=make_duct(nx=5,n=4,nr=8)
        wall=a.walls(["WALL_DUCT"])
        self.assertTrue(audit(a.xyz,a.hex,wall,height=.25,rel=1.e-7)["geometry_pass"])
        for b,f,c,g,perm in a.links:
            self.assertTrue(np.array_equal(side(a.grids[b],f),orient(side(a.grids[c],g),perm)))
        types={"PORT_A":"pressure-inlet","PORT_B":"pressure-outlet","WALL_DUCT":"wall"}
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"project with spaces"
            export(a,analytic_tin(),d,types)
            m,b=d/"grid.msh",d/"grid.bmesh"
            self.assertEqual(fluent(a,m,types,chunk=101)["consumed_sides"],6*len(a.hex))
            self.assertEqual(premesh(a,b,chunk=97)["points"],len(a.xyz))
            with self.assertRaises(FileExistsError):
                export(a,analytic_tin(),d,types)
            with b.open("r+b")as out:
                out.seek(41)
                out.write(b"\x55")
            with self.assertRaises(ValueError):
                premesh(a,b)
            data=bytearray(m.read_bytes())
            pos=data.index(b"\n(",data.index(b"(3013 "))+2
            data[pos:pos+8]=data[pos+4:pos+8]+data[pos:pos+4]
            m.write_bytes(data)
            with self.assertRaises(ValueError):
                fluent(a,m,types)

    def test_grid_passages(self):
        from lattice_pilot import grid_fin,verify_openings
        from passages import trace,section_for_block
        A,openings=grid_fin(angle=-13.)
        self.assertEqual(sum(r["quads"] for r in verify_openings(A,openings)),600)
        src=section_for_block(A,openings[0],4)
        dst=section_for_block(A,openings[0],5)
        wrong=section_for_block(A,openings[1],5)
        with self.assertRaises(ValueError):
            trace(A,src,wrong,8)
        A.nei[tuple(dst[0])]=-1
        with self.assertRaises(ValueError):
            trace(A,src,dst,7)

    def test_vertex_links_and_owner_cycles(self):
        from topology import check
        duo=np.array([[0,1,2,3,4,5,6,7],[1,8,9,2,5,10,11,6]],np.int32)
        with tempfile.TemporaryDirectory() as tmp:
            r=check(duo,12,scratch=tmp)
            self.assertEqual((r["interior_quads"],r["boundary_quads"],r["edges"]),(1,10,20))
            self.assertFalse(list(Path(tmp).iterdir()))
        bad=duo.copy()
        bad[1]=bad[1,[4,5,6,7,0,1,2,3]]
        with self.assertRaises(ValueError):
            check(bad,12)
        touching=np.vstack([duo[0],np.arange(7,15,dtype=np.int32)])
        with self.assertRaises(ValueError):
            check(touching,15,expected_components=2)

    def test_standalone_msh(self):
        from msh_audit import read_header,inspect
        a=make_duct(nx=5,n=4,nr=8)
        types={"PORT_A":"pressure-inlet","PORT_B":"pressure-outlet","WALL_DUCT":"wall"}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"project"
            export(a,analytic_tin(),p,types)
            file=p/"grid.msh"
            h=read_header(file)
            result=inspect(h,tmp,["WALL_DUCT"],.00025,.1)
            self.assertEqual(json.loads(json.dumps(result,allow_nan=False))["topology"],result["topology"])
            self.assertTrue(result["geometry"]["geometry_pass"])
            self.assertEqual(result["topology"]["components"],1)
            self.assertEqual(result["geometry"]["wall_height"]["count"],80)
            self.assertEqual(result["geometry"]["cells"],720)
            with self.assertRaises(ValueError):
                inspect(h,tmp,["PORT_A"],.00025)
            original=file.read_bytes()
            offset=h.zones[0].offset
            broken=bytearray(original)
            broken[offset+16:offset+20]=broken[offset+20:offset+24]
            file.write_bytes(broken)
            with self.assertRaises(ValueError):
                inspect(read_header(file),tmp)
            reversed_face=bytearray(original)
            start=h.zones[-1].offset
            reversed_face[start+4:start+8]=original[start+12:start+16]
            reversed_face[start+12:start+16]=original[start+4:start+8]
            file.write_bytes(reversed_face)
            with self.assertRaises(ValueError):
                inspect(read_header(file),tmp)
            file.write_bytes(original[:-50])
            with self.assertRaises(ValueError):
                read_header(file)
            self.assertEqual(list(Path(tmp).iterdir()),[p])

    def test_rational_quarters(self):
        # Check the written TIN independently of the nodal grid. Loading a surface is not a distance test.
        lines=analytic_tin().splitlines()
        t=np.linspace(0,1,33)
        basis=np.c_[(1-t)**2,2*t*(1-t),t*t]
        for j in range(4):
            start=next(k for k,x in enumerate(lines) if x.startswith(f"define_surface name Sector_{j} "))+5
            rows=np.array([[float(n) for n in s.split(",")]for s in lines[start:start+6]]).reshape(2,3,4)
            for s in (0.,.25,.5,.8,1.):
                q=basis@((1-s)*rows[0]+s*rows[1])
                p=q[:,:3]/q[:,3:]
                np.testing.assert_allclose(p[:,0],s*80.,rtol=1.e-12,atol=1.e-12)
                np.testing.assert_allclose(np.hypot(p[:,1],p[:,2]),12.+s*6.,rtol=1.e-12)

    def test_open_nozzle_with_local_outer_fluid(self):
        from nozzle_pilot import nozzle,check_port,WALLS
        a,mouth,cut=nozzle()
        self.assertEqual(len(a.grids),22)
        self.assertEqual(len(a.hex),89280)
        self.assertEqual(check_port(a,mouth,cut,26)["quads"],912)
        h=audit(a.xyz,a.hex,a.walls(WALLS),height=.25,rel=1.e-9,min_d=.6)
        self.assertTrue(h["geometry_pass"])
        self.assertEqual(h["wall_height"]["count"],2880)
        a.nei[tuple(mouth[0])]=-1-a.names.index("WALL_LIP")
        with self.assertRaises(ValueError):
            check_port(a,mouth,cut,26)

    def test_directed_hinge(self):
        from hinge import measure,rotate
        origin=[5.,2.,3.]
        axis=[0.,0.,2.]
        x=self.p+origin
        y=np.column_stack((-(x[:,1]-2.)+5.,(x[:,0]-5.)+2.,x[:,2]))
        np.testing.assert_allclose(rotate(x,origin,axis,90.),y,atol=1.e-13)
        self.assertAlmostEqual(measure(x,y,origin,axis,1.e-9,90.)["angle_deg"],90.)
        self.assertAlmostEqual(measure(x,y,origin,[0,0,-1],1.e-9,-90.)["angle_deg"],-90.)
        with self.assertRaises(ValueError):
            measure(x,y,origin,axis,1.e-9,-90.)
        with self.assertRaises(ValueError):
            measure(x,y+[0.,0.,.1],origin,axis,.001)
        with self.assertRaises(ValueError):
            measure(np.tile(origin,(4,1)),np.tile(origin,(4,1)),origin,axis,.001)

    def test_finite_volume_pair(self):
        from fv_quality import finite_volume
        # A sheared neighbour exercises the two different cosine tests.
        h=np.array([[0,1,2,3,4,5,6,7],[1,8,9,2,5,10,11,6]],np.int32)
        x=np.vstack([self.p,self.p[[1,2,5,6]]+[1,.5,0]])
        n=np.full((2,6),-1,np.int32)
        n[0,1]=1
        n[1,0]=0
        with tempfile.TemporaryDirectory() as tmp:
            r=finite_volume(x,h,n,tmp,chunk=1)
            self.assertAlmostEqual(r["min_volume"]["value"],1.)
            self.assertAlmostEqual(r["min_neighbor_cosine"]["value"],1./np.sqrt(1.+.25**2))
            self.assertAlmostEqual(r["min_orthogonality"]["value"],1./np.sqrt(1.+.5**2))
            self.assertAlmostEqual(r["max_volume_jump"]["value"],1.)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_patch_smoothing(self):
        from patch_smooth import smooth
        k,j,i=np.indices((5,5,5),dtype=float)
        m=assemble([np.stack([i,j,k],-1)],[['wall']*6],[],0.)
        middle=int(m.grids[0][2,2,2])
        damaged=m.xyz.copy()
        damaged[middle]+=[.32,.19,-.21]
        baseline=damaged.copy()
        new,r=smooth(damaged,m.hex,m.nei,[middle],steps=5,min_d=.1)
        self.assertTrue(np.array_equal(damaged,baseline))
        self.assertEqual(r['changed_nodes'],1)
        self.assertTrue(np.allclose(new,m.xyz))
        self.assertGreater(r['history'][-1]['min_OQ'],r['history'][0]['min_OQ'])
        self.assertGreater(r['history'][-1]['min_D27'],r['history'][0]['min_D27'])
        h=audit(new,m.hex,m.walls(['wall']),height=1.)
        self.assertTrue(h['geometry_pass'])
        keep,report=smooth(new,m.hex,m.nei,[middle])
        self.assertEqual(report['accepted'],0)
        self.assertTrue(np.array_equal(new,keep))
        with self.assertRaises(ValueError):
            smooth(m.xyz,m.hex,m.nei,[m.grids[0][2,2,1]])
        with self.assertRaises(ValueError):
            smooth(m.xyz,m.hex,np.full_like(m.nei,-1),[middle])
        wrong=damaged.copy()
        wrong[middle,0]+=2.
        with self.assertRaises(ValueError):
            smooth(wrong,m.hex,m.nei,[middle])

    def test_independent_project_pair(self):
        from pair_audit import audit_pair
        from msh_audit import read_header
        a=make_duct(nx=5,n=4,nr=8)
        types={"PORT_A":"pressure-inlet","PORT_B":"pressure-outlet","WALL_DUCT":"wall"}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"project"
            export(a,analytic_tin(),p,types)
            m=p/"grid.msh"
            r=audit_pair(p,m,chunk=37)
            self.assertEqual(r["matched_points"],len(a.xyz))
            self.assertEqual(r["cells"],len(a.hex))
            self.assertEqual(r["blocks"],5)
            self.assertEqual(r["boundary_quads"],int((a.nei<0).sum()))
            b=p/"grid.blk"
            clean=b.read_bytes()
            b.write_bytes(clean.replace(b"{ 2 2 2 ",b"{ 2 2 3 ",1))
            with self.assertRaises(ValueError):
                audit_pair(p,m)
            b.write_bytes(clean)
            raw=m.read_bytes()
            h=read_header(m)
            broken=bytearray(raw)
            broken[h.xyz:h.xyz+24]=raw[h.xyz+24:h.xyz+48]
            m.write_bytes(broken)
            with self.assertRaises(ValueError):
                audit_pair(p,m)
            other=bytearray(raw)
            other[h.xyz+77]^=2
            m.write_bytes(other)
            with self.assertRaises(ValueError):
                audit_pair(p,m)
            m.write_bytes(raw)
            saved=p/"grid.bmesh"
            saved.write_bytes(saved.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                audit_pair(p,m)

    def test_wall_layers(self):
        from wall_layers import trace,report,scan
        k,j,i=np.indices((4,2,2))
        m=assemble([np.stack([i,j,np.array([0.,.25,.625,1.375])[k]],-1)],
                   [["side"]*4+["start","end"]],[],0.)
        w=m.walls(["start"])
        a=trace(m.xyz,m.hex,m.nei,w,5)
        self.assertTrue(np.allclose(a[0,:3],[.25,.375,.75]))
        self.assertTrue(np.isnan(a[0,3:]).all())
        r=report(m.xyz,m.hex,w,a)
        self.assertEqual(r['ratios'][1]['p50'],2.)
        self.assertEqual(r['ratios'][2]['missing'],1)
        with self.assertRaises(ValueError):
            trace(m.xyz,m.hex,m.nei,np.array([[0,5]]),3)
        wrong=m.nei.copy()
        wrong[1,4]=-1
        with self.assertRaises(ValueError):
            trace(m.xyz,m.hex,wrong,w,3)
        types={"PORT_A":"pressure-inlet","PORT_B":"pressure-outlet","WALL_DUCT":"wall"}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"project"
            export(make_duct(n=4,nr=8,nx=5),analytic_tin(),p,types)
            z=scan(p/"grid.msh",d,["WALL_DUCT"],3,reserve_gib=0)
            self.assertAlmostEqual(z["all_walls"]["first"]["max"],.00025)
            self.assertEqual(z["zones"]["WALL_DUCT"]["ratios"][1]["count"],80)

    def test_storage(self):
        r=estimate(74187952,75149737,1934128,3<<30,9,18<<30,10<<30,85<<30,.03)
        self.assertEqual(r["faces"],223530920)
        self.assertTrue(r["uns_risk"])
        self.assertLess(r["headroom"],0)

if __name__=="__main__":
    unittest.main(verbosity=2)

