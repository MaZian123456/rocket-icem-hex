"""Preview regression tests. Use with the checked duct pilot, NumPy and optional Numba."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from duct_pilot import make_duct,analytic_tin
from export_pilot import export
from mesh_planes import basis,_cut,_numpy_cut,TOL
from wire_codec import pack,compress
from preview import build,reusable_layout
from verify_preview import verify,Payload

class PreviewTest(unittest.TestCase):
    def test_signed_cycle(self):
        a=np.array([[0,-10000],[2147483647,0],[-2147483648,0],
                    [1250000000,-650000000],[-650000000,1250000000]],np.int32)
        rec=Payload(compress(pack(a)))
        np.testing.assert_array_equal(rec.read(*a.shape),a)
        rec.done()

    def test_plane_through_vertices_edges_and_saddle(self):
        q=np.array([[1,2,3,4,1,0]],np.int32)
        b=np.array([basis('X',0.)])
        for xs,n in [([-1,1,1,-1],1),([0,0,1,1],0),([0,0,-1,-1],1),([0,0,0,0],0),
                     ([-1,0,-1,-1],0),([-2,1,-2,1],2),([-1,2,-1,2],2)]:
            p=np.array([[xs[j],y,z] for j,(y,z) in enumerate([(0,0),(1,0),(1,1),(0,1)])],float)*.001
            a,s=_cut(p,q,b,2,TOL);c,t=_numpy_cut(p,q,b,2,TOL)
            self.assertEqual(len(s),n)
            np.testing.assert_allclose(t,s)
            np.testing.assert_allclose(c,a)
        self.assertAlmostEqual(s[0,1],1.)
        self.assertAlmostEqual(s[0,2],2./3.)
        self.assertAlmostEqual(s[0,3],2./3.)
        self.assertAlmostEqual(s[0,4],1.)

    def test_pilot_and_guards(self):
        with TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            p=Path(tmp)/'case'
            types={'PORT_A':'pressure-inlet','PORT_B':'pressure-outlet','WALL_DUCT':'wall'}
            export(make_duct(n=4,nr=8,nx=5),analytic_tin(),p,types)
            h=p/'grid.msh'
            out=p/'preview.html'
            plan={'model':'示例','angle':-15,'cuts':[{'axis':'X','at':40,'label':'中段'},
                   {'axis':35,'label':'斜切'}]}
            build(h,out,plan,scratch=p)
            report=verify(h,out,-15,True)
            self.assertEqual(report['planes'],2)
            self.assertGreater(report['segments'],10)
            self.assertIn('DecompressionStream',out.read_text(encoding='utf8'))
            layout=reusable_layout(out)
            self.assertNotIn('angle',layout)
            self.assertNotIn('source',layout)
            self.assertNotIn('layers',layout['cuts'][0])
            layout['angle']=10
            copy=p/'newcase.html'
            build(h,copy,layout)
            self.assertEqual(verify(h,copy,10,True)['segments'],report['segments'])
            with self.assertRaises(ValueError): verify(h,out,15)
            with self.assertRaises(ValueError): build(h,out,plan)
            with self.assertRaises(ValueError): build(h,p/'coarse.html',
                {'cuts':[{'axis':'Y','at':999999,'label':'空'}]})
            self.assertFalse((p/'coarse.html').exists())
            plan['embedded_only']=True
            alt=p/'builtins.html'
            build(h,alt,plan)
            self.assertIn('id="custom" hidden disabled',alt.read_text(encoding='utf8'))
            self.assertIn("$('probe').hidden=true",alt.read_text(encoding='utf8'))
            verify(h,alt,-15)
            with out.open('r+b') as stream:
                stream.truncate(2000)
            with self.assertRaises(ValueError): verify(h,out)

if __name__=='__main__': unittest.main(verbosity=2)

